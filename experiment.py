from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset


TARGET = "global_active_power"
SUM_COLS = [
    "global_active_power", "global_reactive_power", "sub_metering_1",
    "sub_metering_2", "sub_metering_3", "sub_metering_remainder",
]
MEAN_COLS = ["voltage", "global_intensity"]
WEATHER_COLS = ["rr", "nbjrr1", "nbjrr5", "nbjrr10", "nbjbrou"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df

def make_datetime(df: pd.DataFrame) -> pd.DatetimeIndex:
    """兼容 Date+Time、datetime、timestamp 或单独 date 等常见格式。"""
    for col in ("datetime", "timestamp", "date_time"):
        if col in df.columns:
            dt = pd.to_datetime(df[col], errors="coerce", dayfirst=True)
            if dt.notna().mean() > 0.9:
                return pd.DatetimeIndex(dt)
    if "date" in df.columns and "time" in df.columns:
        dt = pd.to_datetime(
            df["date"].astype(str) + " " + df["time"].astype(str),
            errors="coerce", dayfirst=True,
        )
        if dt.notna().mean() > 0.9:
            return pd.DatetimeIndex(dt)
    if "date" in df.columns:
        raw = df["date"].astype(str).str.strip()
        # prepare_split.py 输出ISO日期；UCI原始Date则是dd/mm/yyyy。
        is_iso = raw.str.match(r"^\d{4}-\d{2}-\d{2}$").mean() > 0.9
        dt = pd.to_datetime(
            raw, errors="coerce", format="%Y-%m-%d" if is_iso else None,
            dayfirst=not is_iso,
        )
        if dt.notna().mean() > 0.9:
            return pd.DatetimeIndex(dt)
    raise ValueError("找不到可解析的日期时间列；请确认有 Date/Time、datetime 或 timestamp。")

def first_valid(s: pd.Series) -> float:
    x = s.dropna()
    return float(x.iloc[0]) if len(x) else np.nan


def load_and_aggregate(path: str) -> pd.DataFrame:
    """分钟级 -> 天级。缺失值先在时间轴内插，再按作业指定方式聚合。"""
    df = pd.read_csv(path, sep=None, engine="python", na_values=["?", "NA", "null", ""])
    df = normalize_columns(df)
    df.index = make_datetime(df)
    df = df.loc[~df.index.isna()].sort_index()
    df = df.loc[~df.index.duplicated(keep="first")]

    wanted = set(SUM_COLS + MEAN_COLS + WEATHER_COLS)
    available = [c for c in df.columns if c in wanted]
    for c in available:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if TARGET not in df.columns:
        raise ValueError(f"{path} 缺少目标列 {TARGET}")
    # Météo-France 当前月度 CSV 中 RR 已经以 mm 表示，数值精确到 0.1 mm；
    # 例如 49.5 表示 49.5 mm，因此这里不能再次除以 10。

    # 在分钟层面插补电力字段，避免直接求和导致缺测日被系统性低估。
    power_cols = [c for c in SUM_COLS + MEAN_COLS if c in df.columns]
    df[power_cols] = df[power_cols].interpolate(method="time", limit_direction="both")
    weather = [c for c in WEATHER_COLS if c in df.columns]
    if weather:
        df[weather] = df[weather].ffill().bfill()

    # 分表剩余能耗单位为 Wh/分钟，必须在分钟层面计算后再按天求和。
    subs = ["sub_metering_1", "sub_metering_2", "sub_metering_3"]
    if all(c in df.columns for c in [TARGET] + subs):
        df["sub_metering_remainder"] = (
            df[TARGET] * 1000.0 / 60.0 - df[subs].sum(axis=1)
        )

    agg = {}
    for c in SUM_COLS:
        if c in df.columns:
            agg[c] = "sum"
    for c in MEAN_COLS:
        if c in df.columns:
            agg[c] = "mean"
    for c in WEATHER_COLS:
        if c in df.columns:
            agg[c] = first_valid
    daily = df.resample("D").agg(agg)

    # 补齐完全缺失的日期；只在单个 train/test 文件内部插值，不跨测试未来。
    daily = daily.asfreq("D")
    daily = daily.interpolate(method="time", limit_direction="both")

    # 已知日期特征，不使用未来用电信息，可以安全加入输入。
    dow = daily.index.dayofweek.to_numpy()
    doy = daily.index.dayofyear.to_numpy()
    daily["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    daily["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    daily["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    daily["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return daily.astype(np.float32)


class WindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, starts: np.ndarray,
                 input_len: int, horizon: int):
        self.x, self.y = x, y
        self.starts = np.asarray(starts, dtype=np.int64)
        self.input_len, self.horizon = input_len, horizon

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = int(self.starts[i])
        return (
            torch.from_numpy(self.x[s:s + self.input_len]),
            torch.from_numpy(self.y[s + self.input_len:s + self.input_len + self.horizon]),
        )


class LSTMModel(nn.Module):
    def __init__(self, n_features, horizon, hidden=128, dropout=0.2):
        super().__init__()
        self.rnn = nn.LSTM(n_features, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, horizon))

    def forward(self, x):
        z, _ = self.rnn(x)
        return self.head(z[:, -1])


class TransformerModel(nn.Module):
    def __init__(self, n_features, horizon, input_len=90, d_model=128,
                 nhead=4, layers=3, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, input_len, d_model) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(d_model))
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d_model, horizon))

    def forward(self, x):
        z = self.encoder(self.proj(x) + self.pos[:, :x.shape[1]])
        return self.head(torch.cat([z[:, -1], z.mean(dim=1)], dim=-1))


class MSCFormer(nn.Module):
    """多尺度卷积 + 自适应门控 + Transformer + 周期残差预测。"""
    def __init__(self, n_features, horizon, target_idx, input_len=90,
                 d_model=128, nhead=4, layers=3, dropout=0.2):
        super().__init__()
        self.horizon, self.target_idx = horizon, target_idx
        self.in_proj = nn.Conv1d(n_features, d_model, kernel_size=1)
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(d_model, d_model, k, padding=k // 2, groups=4),
                          nn.GELU(), nn.Conv1d(d_model, d_model, 1))
            for k in (3, 7, 15)
        ])
        self.gate = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(d_model, 3))
        self.pos = nn.Parameter(torch.randn(1, input_len, d_model) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model, nhead, 4 * d_model, dropout=dropout, batch_first=True,
            norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(block, layers, norm=nn.LayerNorm(d_model))
        self.delta = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(),
                                   nn.Dropout(dropout), nn.Linear(d_model, horizon))

    def forward(self, x):
        raw_target = x[:, :, self.target_idx]
        z0 = self.in_proj(x.transpose(1, 2))
        weights = torch.softmax(self.gate(z0), dim=-1)
        branch_z = torch.stack([b(z0) for b in self.branches], dim=1)
        z = (branch_z * weights[:, :, None, None]).sum(dim=1) + z0
        z = z.transpose(1, 2) + self.pos[:, :x.shape[1]]
        z = self.encoder(z)
        delta = self.delta(torch.cat([z[:, -1], z.mean(dim=1)], dim=-1))
        # 将最近 7 天按周重复到整个预测区间，网络只需学习相对周期基线的偏差。
        repeat = math.ceil(self.horizon / 7)
        seasonal = raw_target[:, -7:].repeat(1, repeat)[:, :self.horizon]
        return seasonal + delta


def build_model(name, n_features, horizon, target_idx, input_len):
    if name == "lstm":
        return LSTMModel(n_features, horizon)
    if name == "transformer":
        return TransformerModel(n_features, horizon, input_len=input_len)
    if name == "mscformer":
        return MSCFormer(n_features, horizon, target_idx, input_len=input_len)
    raise ValueError(name)


def make_starts(n, input_len, horizon, stride=1):
    last = n - input_len - horizon
    return np.arange(0, last + 1, stride, dtype=np.int64) if last >= 0 else np.array([], dtype=np.int64)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ps), np.concatenate(ys)


def train_one(model, train_loader, val_loader, device, epochs, patience, lr):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best_state, best_val, bad = None, float("inf"), 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(x)
            count += len(x)
        vp, vy = predict(model, val_loader, device)
        val = float(np.mean((vp - vy) ** 2))
        print(f"epoch={epoch:03d} train={total/count:.6f} val={val:.6f}")
        if val < best_val - 1e-6:
            best_val, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_val


def inverse_y(a: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)


def prepare(train_daily, test_daily, input_len, horizon, val_ratio, test_stride):
    # 测试数据只保留训练集已有字段，避免两边列不一致。
    features = [c for c in train_daily.columns if c in test_daily.columns]
    if TARGET not in features:
        raise ValueError("训练集/测试集必须同时含 global_active_power")
    train = train_daily[features].copy()
    test = test_daily[features].copy()

    n = len(train)
    # 验证目标区间必须至少容纳一个完整 horizon。长预测不能简单用最后 15%，
    # 否则 365 天输出窗口会为空。
    holdout_days = max(horizon, int(math.ceil(n * val_ratio)))
    split_day = n - holdout_days
    if split_day < input_len + horizon:
        raise ValueError("训练数据太短，无法同时建立训练与验证窗口。")
    x_scaler = StandardScaler().fit(train.iloc[:split_day].values)
    y_scaler = StandardScaler().fit(train.iloc[:split_day][[TARGET]].values)
    x_train = x_scaler.transform(train.values).astype(np.float32)
    y_train = y_scaler.transform(train[[TARGET]].values).ravel().astype(np.float32)

    starts = make_starts(n, input_len, horizon)
    target_start = starts + input_len
    tr_starts = starts[target_start + horizon <= split_day]
    va_starts = starts[target_start >= split_day]
    if len(tr_starts) == 0 or len(va_starts) == 0:
        raise ValueError("训练/验证窗口为空；请增加数据或减小验证比例。")

    # 以训练末尾 90 天接上测试集；目标起点必须位于测试集。
    context = pd.concat([train.iloc[-input_len:], test], axis=0)
    x_test = x_scaler.transform(context.values).astype(np.float32)
    y_test = y_scaler.transform(context[[TARGET]].values).ravel().astype(np.float32)
    te_starts = make_starts(len(context), input_len, horizon, test_stride)
    te_starts = te_starts[te_starts + input_len >= input_len]
    if len(te_starts) == 0:
        raise ValueError(f"测试集至少需要 {horizon} 天，当前只有 {len(test)} 天。")
    return features, x_scaler, y_scaler, (x_train, y_train, tr_starts, va_starts), (x_test, y_test, te_starts)


def plot_curve(true, pred_runs, dates, title, path):
    mean = np.mean(pred_runs, axis=0)
    std = np.std(pred_runs, axis=0)
    plt.figure(figsize=(13, 5))
    plt.plot(dates, true, label="Ground Truth", color="black", linewidth=1.6)
    plt.plot(dates, mean, label="Prediction (5-run mean)", color="#d62728", linewidth=1.4)
    plt.fill_between(dates, mean - std, mean + std, color="#d62728", alpha=0.18, label="±1 std")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Daily total global active power (sum of kW readings)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", default="data/train.csv")
    p.add_argument("--test-csv", default="data/tes.csv")
    p.add_argument("--models", nargs="+", default=["lstm", "transformer", "mscformer"])
    p.add_argument("--horizons", nargs="+", type=int, default=[90, 365])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--input-len", type=int, default=90)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-ratio", type=float, default=0.15)
    p.add_argument("--test-stride", type=int, default=1)
    p.add_argument("--output-dir", default="outputs")
    args = p.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_daily = load_and_aggregate(args.train_csv)
    test_daily = load_and_aggregate(args.test_csv)
    train_daily.to_csv(out / "daily_train.csv", index_label="date")
    test_daily.to_csv(out / "daily_test.csv", index_label="date")
    print("daily shapes:", train_daily.shape, test_daily.shape)
    print("train range:", train_daily.index.min(), "->", train_daily.index.max())
    print("test range :", test_daily.index.min(), "->", test_daily.index.max())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for horizon in args.horizons:
        pack = prepare(train_daily, test_daily, args.input_len, horizon,
                       args.val_ratio, args.test_stride)
        features, _, y_scaler, tr_pack, te_pack = pack
        xtr, ytr, tr_starts, va_starts = tr_pack
        xte, yte, te_starts = te_pack
        target_idx = features.index(TARGET)
        test_dates = test_daily.index[:horizon]

        for model_name in args.models:
            run_curves, curve_true = [], None
            for seed in args.seeds:
                print(f"\n=== model={model_name} horizon={horizon} seed={seed} ===")
                set_seed(seed)
                train_ds = WindowDataset(xtr, ytr, tr_starts, args.input_len, horizon)
                val_ds = WindowDataset(xtr, ytr, va_starts, args.input_len, horizon)
                test_ds = WindowDataset(xte, yte, te_starts, args.input_len, horizon)
                gen = torch.Generator().manual_seed(seed)
                train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, generator=gen)
                val_loader = DataLoader(val_ds, args.batch_size, shuffle=False)
                test_loader = DataLoader(test_ds, args.batch_size, shuffle=False)
                model = build_model(model_name, len(features), horizon, target_idx, args.input_len)
                model, best_val = train_one(model, train_loader, val_loader, device,
                                            args.epochs, args.patience, args.lr)
                pred_z, true_z = predict(model, test_loader, device)
                pred, true = inverse_y(pred_z, y_scaler), inverse_y(true_z, y_scaler)
                mse = float(np.mean((pred - true) ** 2))
                mae = float(np.mean(np.abs(pred - true)))
                rows.append({"model": model_name, "horizon": horizon, "seed": seed,
                             "mse": mse, "mae": mae, "best_val_scaled_mse": best_val,
                             "n_test_windows": len(test_ds)})
                print(f"TEST mse={mse:.6f} mae={mae:.6f} windows={len(test_ds)}")
                torch.save({"model_state": model.state_dict(), "features": features,
                            "args": vars(args)}, out / f"{model_name}_h{horizon}_seed{seed}.pt")
                run_curves.append(pred[0])
                curve_true = true[0]

            plot_curve(curve_true, np.stack(run_curves), test_dates,
                       f"{model_name}: 90 days -> {horizon} days",
                       out / f"{model_name}_h{horizon}_curve.png")

    details = pd.DataFrame(rows)
    details.to_csv(out / "all_seed_metrics.csv", index=False)
    summary = details.groupby(["model", "horizon"]).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", "std"),
        mae_mean=("mae", "mean"), mae_std=("mae", "std"),
    ).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    print("\n=== FINAL SUMMARY ===")
    print(summary.to_string(index=False))
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
