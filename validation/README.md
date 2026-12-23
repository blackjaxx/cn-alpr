# CN-ALPR 真实数据验证（CRPD_double）

> 语言：[**简体中文**](README.md) | [English](README.en.md)

本目录记录 CN-ALPR 在真实道路监控数据集 **CRPD_double** 上的完整算法验证：验证流程、评价指标口径、全部结果表与对比图、与可比基线（HyperLPR3、FastALPR、传统 CV、ClearLPR、演示权重）的横向对比，以及结论与改进方向。

| 文档 / 目录 | 内容 |
|---|---|
| [`crpd_double_report.md`](crpd_double_report.md) | **完整验证报告**（推荐先读）：验证流程、指标口径、实验设置、全部结果表、17 张对比图、错误归因、结论与改进方向 |
| [`VERIFY.md`](VERIFY.md) | **如何独立核验本结果**：4 级核验步骤（文件完整性 → 指标复算 → 推理重跑 → 训练重跑）、证据链、未分发内容说明、已知偏差 |
| [`results/tables.md`](results/tables.md) | 全部结果表的 Markdown 源（由脚本自动生成） |
| [`results/summary.json`](results/summary.json) | 全部方法、全部指标的结构化结果（检测 / 端到端 / 识别 / 延迟） |
| `results/raw/` | **每个方法的原始输出**：逐框检测/端到端预测（`*_{val,test}_preds.json`）与逐牌识别结果（`*_test_rec.json`），24 个文件约 12 MB；指标复算与出图直接读取 |
| `results/dataset_stats.json` | CRPD_double 数据划分/类型/字符分布聚合统计 |
| `figures/` | 17 张对比图（`01`–`17`，报告正文内嵌） |
| `logs/` | 训练日志（YOLO 逐轮 `yolo26n_crpd_results.csv`、清理后的训练日志、LPRNet 训练日志、`eval_all.log`） |
| `env/` | 验证环境：`system-info.txt`（OS/硬件/Python/依赖/计时口径）、`pip-freeze-cn-alpr.txt`、`pip-freeze-baseline.txt` |
| `MANIFEST.sha256` | 图表、结果、原始输出、日志、环境、配置、脚本与文档（共 88 个文件）的 SHA-256 清单 |
| `scripts/` | 数据准备、推理、评测、核验、出图、计时脚本（22 个，见下文清单） |
| `configs/crpd_finetuned.example.yaml` | 微调权重上的 cn-alpr 推理配置模板 |

---

## 1. 结论速览（CRPD_double test，1102 图 / 2204 牌）

| 维度 | 最佳方法 | 关键指标 | CN-ALPR 微调后 | CN-ALPR 演示权重（zero-shot） |
|---|---|---:|---:|---:|
| 检测 | YOLO26n 微调 | AP50 **0.983** / AP50:95 0.804 / F1 0.964 | 同左（本工程训练） | AP50 0.039 / F1 0.138 |
| 端到端（IoU>0.6 且文本全对） | YOLO26n + ClearLPR | P 0.866 / R 0.979 / **F1 0.919** | F1 **0.703**（P 0.558 / R 0.952） | F1 0.012 |
| 识别（oracle 裁剪，clean n=2188） | ClearLPR（CCPD+CBLPRD） | **92.2%** / CER 0.016 | LPRNet-CN 32×128：58.2% / CER 0.063 | 4.0% / CER 0.359 |
| 单图延迟（M4 Max CPU，ONNX RT） | — | — | 17.6 ms（检测 10.6 + 识别 2×1.6） | 9.7 ms |

**核心判断**

1. **演示权重不能直接用于真实场景**（检测 AP50 0.039、端到端 F1 0.012、识别 4.0%）：合成数据与真实监控域差距过大。
2. **微调后检测端达到 SOTA 级**（AP50 0.983 / AP75 0.970 / AP50:95 0.804，超过 HyperLPR3 检测头 0.948 / 0.857 / 0.675），短目标（<30px）AP50 0.887 vs 0.720。
3. **端到端瓶颈在识别器，不在检测与架构**：失败归因显示 95% 的错误是"框对了但字认错"（n=2204：正确 1243、文本错 898、拒识 21、漏检 39、定位偏差 3）；同一检测器换 ClearLPR 识别器，端到端 F1 从 0.703 → 0.919（超过 HyperLPR3 的 0.854）。
4. **识别错误 90.4% 是省份字符错**（826/914），根源是 **CRPD 官方划分按区域分组、test 省份与 train 不重叠**（train 川牌占 60.4%，云/桂/宁/沪/赣/渝在 train 几乎为 0）：LPRNet-CN 微调后川牌 92.4% vs 非川牌 22.0%。
5. **拒识策略**：整牌平均置信度几乎不校准；改用省份字符熵 `h0≤0.1` 可在 60.1% 覆盖率下达到 87.4% 准确率（不拒识 58.2%）。
6. **效率**：微调管线 17.6 ms/图，比 HyperLPR3（22.1 ms）快约 25%；YOLO26n+ClearLPR 估算 13.2 ms/图。

---

## 2. 数据集

- **名称**：CRPD（Chinese Road Plate Dataset）`CRPD_double`，真实道路监控场景，每图约 2 个车牌，图像以 1920×1080 为主。
- **规模**：train 4000 图 / 7999 牌，val 1000 图 / 1997 牌，test 1102 图 / 2204 牌。
- **标注**：每行 `x1 y1 x2 y2 x3 y3 x4 y4 type content`；`type`：0 蓝牌 / 1 单层黄牌 / 2 双层黄牌 / 3 白牌；`content` 中 `字` 为不可辨认占位符。
- **clean 子集**：文本不含 `字`、长度 7/8 且结构合法（省份 + 字母 + 字母数字），train 7664 / val 1932 / test 2188，用于识别指标口径。
- **⚠️ 划分特性**：CRPD 官方划分按区域分组，test 省份与 train 不重叠。因此所有"在 CRPD train 上微调"的 test 指标都是**跨省泛化**结果，应结合报告中的"川牌 vs 非川牌"分层阅读。
- **获取**：CRPD 数据集不随本仓库分发，请从数据集官方发布渠道下载，并准备为如下目录结构（`crpd_prepare.py` 读取）：

```
$CRPD_DOUBLE_DIR/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

---

## 3. 评价指标口径

| 环节 | 指标 | 定义 |
|---|---|---|
| 检测 | AP50 / AP75 / AP50:95 | COCO 风格，101 点插值，按分数贪心匹配，每图每 GT 最多匹配一次（无 ignore 区）；AP50:95 为 IoU 0.50:0.05:0.95 平均 |
| 检测 | P / R / F1 @val_thr | 置信度阈值在 **val** 上取 F1 最优后固定用于 test；另报 PR 曲线与 F1–置信度曲线 |
| 检测 | 分层 AP50 / Recall | 按 GT 框高（<30 / 30–45 / ≥45 px）与车牌类型（蓝/单黄/双黄/白）分组 |
| 端到端 | CRPD 官方口径 P / R / F1 | 预测框与 GT **IoU > 0.6** 且**文本归一化后完全一致**（仅保留字母数字）；分 accepted（通过规则拒识）与 raw（全部输出）两种口径 |
| 端到端 | 失败归因 / 按尺寸召回 | 正确 / 文本错 / 拒识 / 框定位偏差（0.3≤IoU<0.6）/ 漏检（IoU<0.3） |
| 识别（oracle） | 整牌准确率、CER | 输入为 GT 框外扩 4% 裁剪（双层牌 2:5 拼接为 160×48），与检测器解耦；clean 子集 n=2188 |
| 识别（oracle） | 接受率、接受样本准确率、覆盖率–准确率 | 反映置信度阈值/拒识策略的校准性与收益 |
| 效率 | 单图 / 单牌延迟 | Apple M4 Max CPU、ONNX Runtime，干净环境；端到端 150 张 test 图，识别 400 个裁剪；组合管线延迟按 `检测 + 2.4 × 单牌识别` 估算 |

**防泄漏约定**：阈值只在 val 上选择；模型选择（YOLO 取 val 最佳 epoch、LPRNet 取 best val_acc）只用 val；test 只做一次性评估，不做阈值搜索或超参调整；所有基线使用同一份 test 图像与 GT。

---

## 4. 验证流程

```
CRPD_double 原始标注
  │ crpd_prepare.py：多边形→外接矩形；识别裁剪外扩 4%；双层牌 2:5 拼接为 160×48
  ▼
validation/work/crpd_double/{det, rec, gt.json, stats.json}
  ├─ 检测：YOLO26n（yolo26n.pt 初始化）在 train 上微调 → ONNX
  ├─ 识别：LPRNet-CN 以 --init 从 lprnet.pt 初始化，在 train clean 上微调 → ONNX
  ▼
val 上选阈值（F1 最优）→ test 一次性评估（检测 / 端到端 / 识别 / 延迟）
  ▼
results/*.json → summary.json → results/tables.md → figures/01–17 → 报告
```

各方法（详见报告第 3 节）：

| 方法 | 说明 |
|---|---|
| cn-alpr 演示权重 | 仓库自带合成数据权重，zero-shot |
| cn-alpr 微调管线 | YOLO26n（CRPD train 微调）+ LPRNet-CN（CRPD train clean 微调，32×128） |
| YOLO26n + ClearLPR | 同一微调检测器 + ClearLPR 识别器（组合方法，验证"瓶颈在识别器"） |
| HyperLPR3 | pip `hyperlpr3==0.1.3` 端到端，zero-shot |
| FastALPR | YOLOv9-t 检测 + CCT 拉丁 OCR，zero-shot（语种不匹配，端到端为 0） |
| 传统 CV | HSV 颜色分割 + 形态学 + 轮廓几何筛选，自写，无学习 |
| ClearLPR | 识别器，两版权重（CCPD-only / CCPD+CBLPRD），oracle 裁剪评测 |

---

## 5. 复现步骤

### 5.1 环境

```bash
# 仓库根目录（cn-alpr）
python -m venv .venv && source .venv/bin/activate
pip install -e . -r requirements-train.txt
pip install onnxruntime matplotlib pandas pycocotools pillow
# 第三方基线（可选，仅对比实验需要）
pip install hyperlpr3 fast-alpr fast-plate-ocr
```

脚本统一通过环境变量定位数据，**不包含任何硬编码的本地绝对路径**：

```bash
export CRPD_DOUBLE_DIR=/path/to/CRPD_double     # 必需
export CRPD_SINGLE_DIR=/path/to/CRPD_single     # 可选，仅 crpd_single_crops.py 使用
```

### 5.2 训练（生成微调权重）

```bash
# 1) 数据准备（在 validation/ 目录下执行，产出 validation/work/crpd_double/）
python scripts/crpd_prepare.py

# 2) 检测器（YOLO26n，CRPD train）
python ../training/train_detector.py \
  --data work/crpd_double/det/data.yaml --model yolo26n.pt \
  --imgsz 640 --epochs 30 --batch 32 --device mps --seed 42 \
  --out-pt work/models/yolo26n_crpd.pt --export-onnx work/models/yolo26n_crpd.onnx

# 3) 识别器（LPRNet-CN，从已有 checkpoint 初始化微调）
python ../training/train_recognizer.py \
  --labels work/crpd_double/rec/labels_clean.csv \
  --init ../models/lprnet.pt \
  --out work/models/lprnet_crpd.pt --meta-out work/models/lprnet_crpd_meta.json \
  --img-height 32 --img-width 128 --epochs 24 --batch-size 128 --lr 0.0008 \
  --device auto --export-onnx work/models/lprnet_crpd.onnx
```

> 训练超参以实际脚本默认值与报告第 3 节为准；`--init` 用于从已有 checkpoint 初始化权重（微调）。

### 5.3 推理与评测

```bash
cd validation
# 配置：复制模板并把 /ABS/PATH 替换为 validation 目录的绝对路径
cp configs/crpd_finetuned.example.yaml configs/crpd_finetuned.yaml

python scripts/run_cn_alpr.py --config configs/crpd_finetuned.yaml --split test \
    --out-preds results/finetuned_test_preds.json --out-rec results/finetuned_test_rec.json
python scripts/run_hyperlpr.py
python scripts/run_fastalpr.py
python scripts/run_classical.py
python scripts/run_oracle_rec.py
python scripts/run_clearlpr.py
python scripts/run_hybrid.py

python scripts/eval_all.py
python scripts/apply_timing.py
python scripts/make_report_tables.py
python scripts/fig_dataset.py && python scripts/fig_compare.py
python scripts/fig_province.py && python scripts/fig_rejection.py
python scripts/fig_qualitative.py
```

**第三方资源说明**

- ClearLPR 的识别权重与词表不随本仓库分发，请从其官方发布获取，并放置为：

```
validation/research/clearlpr/
├── tools/vocab.py
└── weights/
    ├── ccpd_cblprd_spatial_auxctc_20261217-222454.onnx   # 默认（CCPD+CBLPRD）
    └── ccpd_spatial_auxctc_20261217-222454.onnx          # CCPD-only
```

- HyperLPR3、FastALPR 通过 pip 安装，首次运行会下载其模型（遵循各自许可）。
- 图表中文字体：macOS 使用 `STHeiti Medium.ttc` / `Heiti SC`；Linux 可改用 Noto Sans CJK（修改 `scripts/fig_*.py` 顶部的字体配置）。

### 5.4 脚本清单

| 脚本 | 作用 |
|---|---|
| `crpd_prepare.py` | CRPD_double → YOLO 检测集（`work/.../det`）+ 识别裁剪（`rec/crops`）+ `gt.json` / `stats.json` / `labels.csv` |
| `crpd_single_crops.py` | 从 CRPD_single 训练集按省份均衡抽样额外识别裁剪（4912 张，用于改进省份覆盖；未参与本次结果） |
| `run_cn_alpr.py` | 运行 cn-alpr 管线（端到端 + oracle 识别） |
| `run_det_only.py` | 仅运行检测器 ONNX，输出统一格式预测 |
| `run_hyperlpr.py` / `run_fastalpr.py` / `run_classical.py` | 三个外部/传统基线推理 |
| `run_oracle_rec.py` | 任意 LPRNet 兼容 ONNX 的 oracle 裁剪识别评测 |
| `run_clearlpr.py` / `run_hybrid.py` | ClearLPR 识别评测 / YOLO26n + ClearLPR 组合管线 |
| `metrics.py` | 统一评测库：检测 AP / P-R-F1 / 分层、端到端 CRPD 口径、识别指标 |
| `verify_results.py` | **独立复算校验**：由 `results/raw` + 本地 CRPD 标注重算全部指标并与 `summary.json` 逐项比对；`--checksums-only` 校验 SHA-256 清单 |
| `eval_all.py` | 汇总所有方法：val 选阈值 → test 评估 → `results/summary.json` 与 CSV |
| `apply_timing.py` | 写入干净环境延迟测量结果 |
| `make_report_tables.py` | 生成 `results/tables.md` |
| `fig_dataset.py` / `fig_compare.py` / `fig_province.py` / `fig_rejection.py` / `fig_qualitative.py` | 生成 `figures/01`–`17` |
| `measure_timing_ours.py` / `measure_timing_ext.py` | 延迟测量（本项目侧 / 外部基线侧） |

---

## 6. 独立核验（如何确认这些结果是真实的）

完整说明见 [`VERIFY.md`](VERIFY.md)，最短路径：

```bash
cd validation
# Level 0：文件完整性（不需要数据集，秒级）
python scripts/verify_results.py --checksums-only      # 88 个文件 SHA-256 全部通过

# Level 1：指标独立复算（需要自己下载的 CRPD_double）
export CRPD_DOUBLE_DIR=/path/to/CRPD_double
python scripts/crpd_prepare.py                         # 生成 work/crpd_double/gt.json
python scripts/verify_results.py                       # 复算 310 个指标并与 summary.json 比对
#   → [PASS] 共比对 310 个指标，不一致 0 个（容差 1e-6）
```

- **证据链**：CRPD 原始标注 → `crpd_prepare.py` → 训练（`logs/`）→ 推理原始输出（`results/raw/`）→ `eval_all.py` → `summary.json` / `tables.md` → `fig_*.py` → `figures/`；每一环都有产物落盘且被 `MANIFEST.sha256` 覆盖。
- **Level 2/3**（可选）：重跑推理（`run_*.py`）与训练（`docs/TRAINING.md`），预期指标一致（浮点/依赖版本差异见 `VERIFY.md` 第 3 节）。
- **未分发内容**：CRPD 图像与标注、微调后的模型权重、ClearLPR 权重（原因与获取方式见 `VERIFY.md` 第 5 节）。

---

## 7. 注意事项与局限

1. **CRPD 官方划分跨省**（见第 2 节），微调模型的 test 指标是跨省泛化下限；同分布部署表现会更高，但也意味着**部署到训练集未覆盖的省份时识别率会断崖式下跌**，必须用省份均衡数据或省份覆盖更全的识别器。
2. **双层黄牌 12 张、白牌 2 张**，这两类指标统计噪声大，仅作定性参考。
3. **演示权重为 zero-shot**，FastALPR 为拉丁 OCR（语种不匹配），其端到端数字反映"开箱即用"水平，不代表架构上限。
4. **延迟为单线程 CPU 均值**，未做批处理/量化优化；不同硬件上排序可能变化；延迟测量为单次运行统计，未做多轮重复。
5. **YOLO26n 训练实际完成 18/30 轮**（第 19 轮因瞬态文件读取错误中断；epoch 17 与 18 的 test AP50 分别为 0.9830 / 0.9833，指标已趋平），后续可用实体副本续训剩余轮次。
6. **未做 CCPD / CBLPRD 同口径评测**；ClearLPR 在 CCPD/CBLPRD 上训练，若换用 CCPD test 比较，其优势会缩小。
7. **已随仓库提供**：汇总结果、图表、逐框/逐牌原始输出、训练日志、环境清单、SHA-256 清单与核验脚本；**未随仓库提供**：CRPD 图像与标注、微调模型权重、ClearLPR 权重（见 `VERIFY.md` 第 5 节）。
