# 家庭用电多步预测实验

本项目对应课程作业中的实验部分：用过去 90 天预测未来 90 天和 365 天，分别训练 LSTM、Transformer 和改进模型 MSCFormer；每个组合运行 5 个随机种子，输出测试集 MSE/MAE 的均值和标准差，并绘制预测曲线。

## 数据放置

```text
ml_power_experiment/
├── data/
│   ├── train.csv
│   └── tes.csv   # 若老师给的是 test.csv，也可在命令中修改
├── experiment.py
├── prepare_split.py
└── requirements.txt
```

CSV 至少应包含日期/时间列和 `global_active_power`。代码也会自动使用作业中列出的其他电力与天气字段。
Météo-France 当前月度 CSV 的 `RR` 已经以 mm 表示，并精确到 0.1 mm；例如
`49.5` 表示 49.5 mm，代码不会再次除以 10。

从UCI原始分钟数据生成按日训练/测试文件（最后365个完整日作为测试集）：

```bash
python prepare_split.py --power household_power_consumption.txt \
  --weather MENS_departement_92_periode_1950-2024.csv.gz \
  --out-dir data
```

## 安装与运行

```bash
cd ml_power_experiment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python experiment.py \
  --train-csv data/train.csv \
  --test-csv data/tes.csv \
  --models lstm transformer mscformer \
  --horizons 90 365 \
  --seeds 42 43 44 45 46 \
  --epochs 100 --patience 15
```

快速检查代码和数据流程（不作为最终结果）：

```bash
python experiment.py --train-csv data/train.csv --test-csv data/tes.csv \
  --models lstm --horizons 90 --seeds 42 --epochs 2 --patience 1
```

结果位于 `outputs/`：

- `daily_train.csv`、`daily_test.csv`：按天处理后的数据；
- `all_seed_metrics.csv`：每轮实验的 MSE/MAE；
- `summary.csv`：每种模型、每个预测长度的均值和标准差；
- `*_curve.png`：真实值与 5 轮平均预测曲线；
- `*_seed*.pt`：每轮最优模型参数。

## 改进模型说明

MSCFormer 先用 3/7/15 天三个尺度的一维卷积分支提取短、中、长局部模式，通过输入相关的门控权重自适应融合，再用 Transformer 编码 90 天全局依赖。输出端使用“最近 7 天周期基线 + 学习残差”的方式生成多步预测，有助于保留周周期并降低 365 天直接预测难度。
