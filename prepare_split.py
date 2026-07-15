"""UCI分钟级用电 -> 按天的data/train.csv和data/tes.csv，可选合并月度天气。"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

SUM_COLS = ["global_active_power", "global_reactive_power", "sub_metering_1",
            "sub_metering_2", "sub_metering_3"]
MEAN_COLS = ["voltage", "global_intensity"]
WEATHER_COLS = ["rr", "nbjrr1", "nbjrr5", "nbjrr10", "nbjbrou"]
SCEAUX_LAT, SCEAUX_LON = 48.7785, 2.2903


def haversine_km(lat, lon):
    lat1, lon1 = np.radians(SCEAUX_LAT), np.radians(SCEAUX_LON)
    lat2, lon2 = np.radians(lat.astype(float)), np.radians(lon.astype(float))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def load_power_daily(path):
    df = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False,
                     dtype={"Date": str, "Time": str})
    df.columns = df.columns.str.strip().str.lower()
    df.index = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str),
                              format="%d/%m/%Y %H:%M:%S", errors="coerce")
    df = df.loc[~df.index.isna()].sort_index()
    df = df.loc[~df.index.duplicated(keep="first")]

    # 删除原始文件首尾不完整日，防止把不足1440分钟的部分日当成完整日。
    counts = df.groupby(df.index.normalize()).size()
    incomplete = counts[counts != 1440]
    if len(incomplete):
        print("删除非完整日期（日期: 分钟数）：\n" + incomplete.to_string())
    df = df[df.index.normalize().isin(counts[counts == 1440].index)]

    numeric = SUM_COLS + MEAN_COLS
    for c in numeric:
        if c not in df:
            raise ValueError(f"用电文件缺少列：{c}")
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[numeric] = df[numeric].interpolate(method="time", limit_direction="both")
    df["sub_metering_remainder"] = (
        df["global_active_power"] * 1000 / 60
        - df[["sub_metering_1", "sub_metering_2", "sub_metering_3"]].sum(axis=1)
    )
    agg = {c: "sum" for c in SUM_COLS + ["sub_metering_remainder"]}
    agg.update({c: "mean" for c in MEAN_COLS})
    daily = df.resample("D").agg(agg).dropna()
    daily.index.name = "date"
    return daily


def load_weather(path, start, end, station=None):
    w = pd.read_csv(path, sep=";", compression="infer", dtype={"NUM_POSTE": str},
                    low_memory=False)
    w.columns = w.columns.str.strip().str.lower()
    needed = ["num_poste", "nom_usuel", "lat", "lon", "aaaamm"] + WEATHER_COLS
    missing = [c for c in needed if c not in w]
    if missing:
        raise ValueError(f"天气文件缺少列：{missing}")
    for c in ["lat", "lon", "aaaamm"] + WEATHER_COLS:
        w[c] = pd.to_numeric(w[c], errors="coerce")
    first, last = start.year * 100 + start.month, end.year * 100 + end.month
    w = w[w["aaaamm"].between(first, last)].copy()
    expected = len(pd.period_range(start, end, freq="M"))

    if station is None:
        rows = []
        for keys, g in w.groupby(["num_poste", "nom_usuel", "lat", "lon"], dropna=False):
            rows.append({"num_poste": keys[0], "nom_usuel": keys[1], "lat": keys[2],
                         "lon": keys[3], "months": g["aaaamm"].nunique(),
                         "coverage": float(g[WEATHER_COLS].notna().mean().mean())})
        table = pd.DataFrame(rows).dropna(subset=["lat", "lon"])
        table["distance_km"] = haversine_km(table["lat"], table["lon"])
        table = table[table["months"] == expected]
        if table.empty:
            raise ValueError("没有覆盖全部月份的天气站；请检查文件或合并邻近部门数据。")
        table = table.sort_values(["coverage", "distance_km"], ascending=[False, True])
        print("候选天气站（前10）：\n" + table.head(10).to_string(index=False))
        station = str(table.iloc[0]["num_poste"])

    chosen = w[w["num_poste"].astype(str) == str(station)].copy()
    if chosen.empty:
        raise ValueError(f"找不到天气站：{station}")
    chosen = chosen.sort_values("aaaamm").drop_duplicates("aaaamm")

    # 对天气缺失值进行线性插值
    chosen[WEATHER_COLS] = chosen[WEATHER_COLS].interpolate(
        limit_direction="both"
    )

    # 按照课程作业要求：
    # RR原始记录单位为0.1 mm，因此需要除以10转换为mm
    chosen["rr"] = chosen["rr"] / 10.0

    print(
        f"最终天气站："
        f"{chosen.iloc[0]['num_poste']} "
        f"{chosen.iloc[0]['nom_usuel']}"
    )

    print("转换后的前5条RR：")
    print(chosen[["aaaamm", "rr"]].head())

    return chosen[["aaaamm"] + WEATHER_COLS], str(station)



    # chosen = chosen.sort_values("aaaamm").drop_duplicates("aaaamm")
    # chosen[WEATHER_COLS] = chosen[WEATHER_COLS].interpolate(limit_direction="both")
    # print(f"最终天气站：{chosen.iloc[0]['num_poste']} {chosen.iloc[0]['nom_usuel']}")
    # # 当前官方CSV的RR已经是mm（如49.5即49.5 mm），不再除以10。
    # return chosen[["aaaamm"] + WEATHER_COLS], str(station)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--power", required=True)
    p.add_argument("--weather")
    p.add_argument("--station", help="可选：固定8位NUM_POSTE；不填则自动选站")
    p.add_argument("--test-days", type=int, default=365)
    p.add_argument("--out-dir", default="data")
    args = p.parse_args()

    daily = load_power_daily(args.power)
    station = None
    if args.weather:
        monthly, station = load_weather(args.weather, daily.index.min(), daily.index.max(),
                                        args.station)
        daily["aaaamm"] = daily.index.year * 100 + daily.index.month
        daily = daily.reset_index().merge(monthly, on="aaaamm", how="left",
                                          validate="many_to_one").set_index("date")
        daily = daily.drop(columns="aaaamm")
        if daily[WEATHER_COLS].isna().any().any():
            raise ValueError("合并后仍有天气缺失值，请检查所选站的月份覆盖。")

    if len(daily) < args.test_days + 90 + 365:
        raise ValueError("完整日数量不足以支持90天输入、365天输出和测试集。")
    train, test = daily.iloc[:-args.test_days], daily.iloc[-args.test_days:]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", date_format="%Y-%m-%d")
    test.to_csv(out / "tes.csv", date_format="%Y-%m-%d")

    print("\n划分完成")
    print(f"全部：{len(daily)}天，{daily.index.min().date()} -> {daily.index.max().date()}")
    print(f"train：{len(train)}天，{train.index.min().date()} -> {train.index.max().date()}")
    print(f"test ：{len(test)}天，{test.index.min().date()} -> {test.index.max().date()}")
    if station:
        print(f"天气站NUM_POSTE：{station}")
    print(f"已生成：{out / 'train.csv'} 和 {out / 'tes.csv'}")


if __name__ == "__main__":
    main()
