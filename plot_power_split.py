from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


TRAIN_CSV = "outputs/daily_train.csv"
TEST_CSV = "outputs/daily_test.csv"
OUTPUT_PATH = "figure1_power_train_test_split.png"


def load_daily_csv(path):
    df = pd.read_csv(path)

    if "date" not in df.columns:
        raise ValueError(f"{path} 中没有date列")

    if "global_active_power" not in df.columns:
        raise ValueError(f"{path} 中没有global_active_power列")

    df["date"] = pd.to_datetime(
        df["date"],
        format="%Y-%m-%d",
        errors="coerce",
    )

    df["global_active_power"] = pd.to_numeric(
        df["global_active_power"],
        errors="coerce",
    )

    df = df.dropna(
        subset=["date", "global_active_power"]
    )

    return df.sort_values("date")


# 1. 读取数据
train = load_daily_csv(TRAIN_CSV)
test = load_daily_csv(TEST_CSV)

# 2. 合并训练集和测试集
all_data = pd.concat(
    [train, test],
    ignore_index=True,
).sort_values("date")

# 3. 检查日期和数据量
print("全部数据：", len(all_data), "天")
print(
    "全部日期：",
    all_data["date"].min(),
    "->",
    all_data["date"].max(),
)

print("训练集：", len(train), "天")
print(
    "训练日期：",
    train["date"].min(),
    "->",
    train["date"].max(),
)

print("测试集：", len(test), "天")
print(
    "测试日期：",
    test["date"].min(),
    "->",
    test["date"].max(),
)

if len(all_data) != 1440:
    print(f"警告：合并后不是1440天，而是{len(all_data)}天")

# 4. 测试集起始日期
test_start = pd.Timestamp("2009-11-26")

# 5. 绘图
plt.style.use("seaborn-v0_8-whitegrid")

fig, ax = plt.subplots(figsize=(15, 6))

# 完整1440天曲线
ax.plot(
    all_data["date"],
    all_data["global_active_power"],
    color="#245B78",
    linewidth=0.9,
    label="Daily global active power",
)

# 测试集所在区域添加浅色背景
ax.axvspan(
    test_start,
    all_data["date"].max(),
    color="#F4A261",
    alpha=0.15,
    label="Test period",
)

# 训练集和测试集分界线
ax.axvline(
    test_start,
    color="#C23B22",
    linestyle="--",
    linewidth=2,
    label="Test starts: 2009-11-26",
)

# 在分界线旁标注日期
ax.annotate(
    "Test starts\n2009-11-26",
    xy=(test_start, ax.get_ylim()[1]),
    xytext=(10, -10),
    textcoords="offset points",
    color="#C23B22",
    fontsize=10,
    verticalalignment="top",
)

# 标题及坐标轴
ax.set_title(
    "Daily Global Active Power and Train/Test Split",
    fontsize=16,
    fontweight="bold",
    pad=15,
)

ax.set_xlabel("Date", fontsize=12)

ax.set_ylabel(
    "Daily total global active power\n"
    "(sum of one-minute kW readings)",
    fontsize=12,
)

# 每隔6个月显示一个日期
ax.xaxis.set_major_locator(
    mdates.MonthLocator(interval=6)
)

ax.xaxis.set_major_formatter(
    mdates.DateFormatter("%Y-%m")
)

plt.setp(
    ax.get_xticklabels(),
    rotation=35,
    horizontalalignment="right",
)

# 美化
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=3, fontsize=9)

# 底部说明
description = (
    f"Train: {train['date'].min():%Y-%m-%d} to "
    f"{train['date'].max():%Y-%m-%d}, {len(train)} days    |    "
    f"Test: {test['date'].min():%Y-%m-%d} to "
    f"{test['date'].max():%Y-%m-%d}, {len(test)} days"
)

fig.text(
    0.5,
    0.01,
    description,
    horizontalalignment="center",
    fontsize=9,
    color="#4B5563",
)

plt.tight_layout(rect=(0, 0.05, 1, 1))

# 300 DPI适合粘贴到Word报告
Path(OUTPUT_PATH).parent.mkdir(
    parents=True,
    exist_ok=True,
)

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.show()

print("图片已保存：", OUTPUT_PATH)
