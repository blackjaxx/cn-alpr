# 如何核验本验证结果（VERIFY）

> 语言：[**简体中文**](VERIFY.md) | [English](VERIFY.en.md)

本文件回答一个问题：**第三方如何确认 `validation/` 里的数字、表格和图表是真实可复现的，而不是"写出来的"？**

核验分 4 级，由轻到重：**① 文件完整性（秒级，不需要数据集）→ ② 指标独立复算（分钟级，需要 CRPD 数据集）→ ③ 推理重跑 → ④ 训练重跑**。

---

## 0. 证据链一览

| 环节 | 产物 | 位置 | 核验方式 |
|---|---|---|---|
| 原始数据 | CRPD_double（图像 + 标注） | **不随仓库分发**（数据集许可），需自行下载 | 按 `README.md` 第 2、5 节准备 |
| 数据转换 | `gt.json`、`stats.json`、YOLO/识别裁剪 | `stats.json` 聚合统计已随仓库提供（`results/dataset_stats.json`）；`gt.json` 由脚本从用户本地数据生成 | `scripts/crpd_prepare.py` |
| 训练过程 | 训练日志、逐轮指标、超参 | `logs/`（YOLO 逐轮 `yolo26n_crpd_results.csv`、清理后的训练日志、LPRNet 训练日志、多种子 / 同分布 / 单类检测训练日志、`eval_all.log`） | 对照报告第 3 节与 `docs/TRAINING.md` 重跑 |
| 原始输出 | 每个方法在 val/test 的逐框检测结果、逐牌识别结果（含多种子、同分布、CRPD_single） | `results/raw/*.json`（42 个文件，约 18.3 MB） | 直接打开检查；被 `verify_results.py` 读取 |
| 汇总结果 | 全部指标的结构化结果 | `results/summary.json`（主实验）、`results/summary_single.json` / `summary_indist.json` / `summary_multiseed.json` / `bootstrap_ci.json` / `ablation_margin.json`（补充实验）、`results/tables.md`、`results/*_table.csv` | `scripts/eval_all.py` 与 `eval_single.py` / `eval_indist.py` / `eval_multiseed.py` / `bootstrap_ci.py` / `ablation_margin.py` 重算；`verify_results.py` 逐项比对 |
| 图表 | 22 个图（编号 01–21，含 10b） | `figures/01–21*.png` | `scripts/fig_*.py`、`fig_extra.py` 由 `summary*.json` + `results/raw` 重新生成 |
| 运行环境 | 依赖版本、硬件、计时口径 | `env/system-info.txt`、`env/pip-freeze-*.txt` | 对照复现 |
| 完整性 | 图表、结果、原始输出、日志、环境、脚本与文档的 SHA-256 | `MANIFEST.sha256`（141 个文件） | `sha256sum -c` 或 `verify_results.py --checksums-only` |

**原始输出格式**（便于人工抽查）：

- 检测/端到端：`results/raw/<方法>_{val,test}_preds.json`
  ```json
  {"method": "...", "split": "test", "conf": 0.05, "timing_ms": {...},
   "images": {"37_0019.jpg": [{"bbox": [x1,y1,x2,y2], "score": 0.867, "text": "云C75W12",
                               "raw_text": "云C75W12", "confidence": 0.971,
                               "accepted": true, "reason": "ok", "type/class_id": 0, ...}]}}
  ```
- 识别（oracle 裁剪）：`results/raw/<识别器>_test_rec.json`
  ```json
  {"tag": "lprnet_crpd", "split": "test", "min_conf": 0.8, "timing_ms": {...},
   "records": [{"image": "37_0019.jpg", "plate_idx": 0, "type": 0, "clean": true,
                "gt": "沪C75W12", "raw": "云C75W12", "conf": 0.890,
                "accepted": true, "text": "云C75W12", "reason": "ok"}]}
  ```
  其中 `raw` 是识别器未经规则修改的原始解码文本，`gt` 是 CRPD 标注文本，`clean` 标记是否属于 clean 子集。

---

## 1. 核验 Level 0：文件完整性（不需要数据集）

```bash
cd validation
sha256sum -c MANIFEST.sha256            # Linux；macOS 用: shasum -a 256 -c MANIFEST.sha256
# 或
python scripts/verify_results.py --checksums-only
```

期望：`校验 141 个文件，失败 0 个`。该清单覆盖 `figures/`、`results/`（含 `raw/`）、`logs/`、`env/`、`configs/`、`scripts/` 以及 `README*.md`、`VERIFY*.md`、`crpd_double_report*.md`、`PUBLICATION*.md`、`references.bib`。

> 作用：确认你拿到的图表、汇总表、原始预测、日志与生成 `MANIFEST.sha256` 时一致，没有被改动或替换。

---

## 2. 核验 Level 1：指标独立复算（推荐，分钟级）

**核心思路**：仓库里保存了每个方法对每张图的**原始预测**；你只需用自己下载的 CRPD 标注生成 `gt.json`，就能用评测库把全部指标重新算一遍，并与 `results/summary.json` 逐项比对。

```bash
cd validation
export CRPD_DOUBLE_DIR=/path/to/CRPD_double       # 你本地下载的 CRPD_double
python scripts/crpd_prepare.py                    # 生成 validation/work/crpd_double/gt.json（不重新训练）
python scripts/verify_results.py                  # 复算并比对
```

本仓库执行时的真实输出（2026-12-23）：

```
[gt] test 图像 1102 张 / GT 牌 2204 个；val 图像 1000 张 / GT 牌 1997 个

== 检测（COCO AP + val 阈值固定后的 P/R/F1）==
  OK   demo       AP50=0.0387 AP50-95=0.0202 val_thr=0.10 F1@thr=0.1385
  OK   classical  AP50=0.4705 AP50-95=0.2848 val_thr=0.50 F1@thr=0.5911
  OK   fastalpr   AP50=0.9025 AP50-95=0.5736 val_thr=0.25 F1@thr=0.8754
  OK   hyperlpr3  AP50=0.9478 AP50-95=0.6747 val_thr=0.85 F1@thr=0.9195
  OK   yolo26n    AP50=0.9830 AP50-95=0.8036 val_thr=0.70 F1@thr=0.9643

== 端到端（CRPD 口径：IoU>0.6 且文本完全一致）==
  OK   hyperlpr3  thr=0.85 accepted P=0.7660 R=0.9640 F1=0.8536
  OK   fastalpr   thr=0.25 accepted P=0.0000 R=0.0000 F1=0.0000
  OK   demo       thr=0.10 accepted P=0.0985 R=0.0062 F1=0.0117
  OK   finetuned  thr=0.70 accepted P=0.5579 R=0.9518 F1=0.7035
  OK   hybrid     thr=0.70 accepted P=0.8663 R=0.9792 F1=0.9193

== 识别（oracle GT 裁剪，clean 子集）==
  OK   demo             n=2188 exact=0.0398 CER=0.3594 accepted=0.384
  OK   lprnet32         n=2188 exact=0.5823 CER=0.0633 accepted=0.991
  OK   lprnet48         n=2188 exact=0.5731 CER=0.0648 accepted=0.981
  OK   clearlpr_ccpd    n=2188 exact=0.7943 CER=0.0919 accepted=1.000
  OK   clearlpr_cblprd  n=2188 exact=0.9223 CER=0.0159 accepted=1.000

== 补充实验（多种子、单类检测消融、同分布对照、CRPD_single 跨数据集）==
  OK   det  yolo26n_seed42     AP50=0.9830 AP50-95=0.8036 F1@0.70=0.9643
  OK   det  yolo26n_seed0      AP50=0.9862 AP50-95=0.8176 F1@0.70=0.9713
  OK   det  yolo26n_seed1      AP50=0.9871 AP50-95=0.8189 F1@0.70=0.9720
  OK   det  yolo26n_singlecls  AP50=0.9874 AP50-95=0.8171 F1@0.70=0.9770
  OK   e2e  seed42             P=0.5579 R=0.9518 F1=0.7035
  OK   e2e  seed0              P=0.5628 R=0.9208 F1=0.6986
  OK   e2e  seed1              P=0.5664 R=0.9183 F1=0.7006
  OK   rec  lprnet32_seed42    n=2188 exact=0.5823 CER=0.0633
  OK   rec  lprnet32_seed0     n=2188 exact=0.5567 CER=0.0680
  OK   rec  lprnet32_seed1     n=2188 exact=0.5667 CER=0.0659
  OK   indist det  test_in n_img=800 AP50=0.9840 AP50-95=0.7764 F1=0.9662
  OK   indist e2e  P=0.8837 R=0.9325 F1=0.9074
  OK   indist rec  lprnet32_full_on_test_in   n=1525 exact=0.9974 CER=0.0019
  OK   indist rec  lprnet_indist_on_test_in   n=1525 exact=0.9174 CER=0.0159
  OK   indist rec  lprnet_indist_on_test      n=2188 exact=0.5439 CER=0.0701
  OK   single rec  lprnet32           n=1062 exact=0.1949 CER=0.1188
  OK   single rec  clearlpr_cblprd    n=1062 exact=0.9331 CER=0.0110
  OK   single det  AP50=0.9901 AP50-95=0.8232
  OK   single e2e  hyperlpr3    P=0.8208 R=0.9910 F1=0.8979
  OK   single e2e  finetuned    P=0.1633 R=0.9415 F1=0.2783
  OK   single e2e  hybrid       P=0.7958 R=0.9970 F1=0.8851

[summary] 共比对 391 个指标，不一致 0 个（容差 1e-06）
[PASS] 所有指标均可由仓库内原始预测 + CRPD 标注独立复算复现。
```

**比对范围**（391 项）：主实验（310 项）——检测的 AP50/AP75/AP50:95、val 阈值、阈值下的 P/R/F1、最优 F1、按尺寸/类型分层召回、预测数；端到端的 accepted/raw 的 P/R/F1/TP/FP/FN、按类型召回、clean 召回、匹配统计（text_ok / text_wrong / unmatched_fp）；识别的 n、整牌准确率、CER、接受率、接受样本准确率、覆盖率×准确率、按类型准确率、全集准确率。补充实验——多种子 / 单类检测消融（`summary_multiseed.json`：YOLO seed 42/0/1 与单类检测器的 AP50、AP50:95、F1@0.70，端到端 F1，LPRNet seed 42/0/1 的准确率与 CER）；同分布对照（`summary_indist.json`：test_in 上重训检测器的 AP50 / AP50:95 / F1、重训管线的端到端 P/R/F1、重训与全量 LPRNet 在 test_in 与官方 test 上的识别指标）；CRPD_single（`summary_single.json`：检测 AP50 / AP50:95 / F1、HyperLPR3 / cn-alpr / hybrid 的端到端 P/R/F1、LPRNet 与 ClearLPR 的识别指标）。复算 CRPD_single 的检测 / 端到端需要 `scripts/crpd_single_prepare.py` 生成的 `work/crpd_single/gt.json`；没有时脚本会跳过这两项并提示（识别指标仍会复算）。

**手动抽查示例**（不依赖脚本也能核对）：

- 端到端（`finetuned`，阈值 0.70）：TP=1243、FP=985、FN=63 → P = 1243/(1243+985) = **0.5579**，R = 1243/(1243+63) = **0.9518**，F1 = 2PR/(P+R) = **0.7035**。
- 识别（`lprnet32`，clean n=2188）：整牌全对 1274 个 → 1274/2188 = **0.5823**；`raw` 与 `gt` 完全相等的判定为精确字符串相等（CRPD 文本已归一化为大写字母数字）。
- 检测（`yolo26n`，score≥0.5）：TP=2188、FP=225、FN=16 → R = 2188/2204 = 0.9927，P = 2188/(2188+225) = 0.9068。

**两点如实说明**

1. `verify_results.py` 复用的是 `scripts/metrics.py`（与生成 `summary.json` 的 `eval_all.py` 同一套实现）。它证明的是"**汇总数字与原始预测自洽**"；指标定义本身是否合理，请看报告第 2 节，必要时可对照上面的手动算式与 `metrics.py` 源码（约 400 行，AP 采用 COCO 101 点插值、端到端按 CRPD 官方口径 IoU>0.6 且文本全等）自行审查。
2. `gt.json` 由 `crpd_prepare.py` 从你本地的 CRPD 标注生成（多边形 → 外接矩形，clean 判定规则见脚本与报告 1.1 节）。若你使用的 CRPD 版本/标注与官方发布一致，复算结果应逐位一致；容差默认 `1e-6`，可用 `--tol` 调整。

---

## 3. 核验 Level 2：推理重跑（需要模型权重，可选）

如果你希望验证"原始预测本身是不是真的由模型跑出来的"，可以重跑推理（微调权重与 ClearLPR 权重不随仓库分发，需按 `README.md` 5.2 训练或自行获取）：

```bash
cd validation
# 微调管线（需要 configs/crpd_finetuned.yaml 与 work/models/ 下的 ONNX）
python scripts/run_cn_alpr.py --config configs/crpd_finetuned.yaml --split test \
    --out-preds results/finetuned_test_preds.json --out-rec results/finetuned_test_rec.json
# 外部基线（pip 安装 hyperlpr3 / fast-alpr 后）
python scripts/run_hyperlpr.py
python scripts/run_fastalpr.py
# 重新汇总（会重写 summary.json / CSV，注意先备份）
python scripts/eval_all.py
```

预期：重跑后 `summary.json` 的指标与仓库版本一致。可能的合理差异：

- ONNX Runtime / 硬件不同导致浮点微小差异，个别分数处于阈值（如 0.70）附近的框可能翻转，AP 变化通常在 1e-3 量级以内；
- HyperLPR3 / FastALPR 新版本默认模型或预处理变化（本仓库验证版本见 `env/pip-freeze-baseline.txt`：`hyperlpr3==0.1.3`、`fast-alpr==0.4.0`）；
- 图像解码库版本差异（OpenCV 5.1.0）。

> 说明：`results/raw/` 中的原始预测是在 `env/system-info.txt` 所述环境（macOS 27.3.1 / Apple M4 Max / Python 3.13.12 / onnxruntime 1.32.0 / numpy 2.5.5 / opencv 5.1.0）下生成的。

---

## 4. 核验 Level 3：训练重跑（最重，完整复现）

数据准备与训练命令见 `README.md` 5.2 节，要点：

| 项 | 设置 | 证据 |
|---|---|---|
| 检测器 | YOLO26n（`yolo26n.pt` 初始化），输入 640，2 类，batch 32，计划 30 轮，seed 42，MPS | `logs/yolo26n_crpd_results.csv`（逐轮 P/R/mAP50/mAP50-95，共 18 轮）、`logs/train_yolo26n_clean.log`（含第 19 轮因瞬态文件读取错误中断的报错） |
| 识别器 32×128 | LPRNet-CN 从 `models/lprnet.pt` 初始化（`--init`），train clean 7664 / val 1932，24 轮，best val_acc 61.75% | `logs/train_lprnet_crpd.log` |
| 识别器 48×160 | 同上，36 轮，best val_acc 58.70% | `logs/train_lprnet_crpd48.log` |
| 多种子 | YOLO seed 0/1（18 轮，同超参）；LPRNet seed 0/1（24 轮，同超参） | `logs/train_yolo26n_seed{0,1}.log`、`logs/train_lprnet_crpd_seed{0,1}.log`；`results/summary_multiseed.json` |
| 同分布对照 | train 按图 70/10/20（seed 0）重训 YOLO26n（18 轮）与 LPRNet（24 轮） | `logs/train_yolo26n_indist.log`、`logs/train_lprnet_indist.log`；`results/summary_indist.json` |
| 单类检测消融 | 标签合并为 1 类，12 轮 | `logs/train_yolo26n_singlecls.log`；`results/summary_multiseed.json` |
| 阈值选择 | 每个检测/端到端方法在 val 上取 F1 最优置信度，固定用于 test | `results/summary.json` 的 `val_thr`；`eval_all.log` |

**已知偏差（如实披露）**：YOLO26n 计划 30 轮、实际完成 18 轮（第 19 轮因瞬态读取错误中断；epoch 17 与 18 的 test AP50 分别为 0.9830 / 0.9833，指标已趋平，取 epoch 17 `best.pt`）。重跑完整 30 轮可能得到略高的指标。

---

## 5. 未随仓库分发的内容及原因

| 内容 | 原因 | 获取方式 |
|---|---|---|
| CRPD_double / CRPD_single 图像与标注 | 数据集许可；仓库不二次分发数据 | 从 CRPD 官方发布渠道下载；按 `README.md` 第 2 节目录结构放置 |
| 微调后的模型权重（`yolo26n_crpd.*`、`lprnet_crpd*.onnx/.pt`） | 体积（约 80 MB）且可由训练脚本复现 | 按 `README.md` 5.2 训练；或仅用于复核时可不重跑推理（Level 1 不需要权重） |
| ClearLPR 权重与词表 | 第三方资源，遵循其许可 | 从 ClearLPR 官方发布获取，放置路径见 `README.md` 5.3 |
| HyperLPR3 / FastALPR 模型 | pip 包首次运行自动下载 | `pip install hyperlpr3==0.1.3 fast-alpr==0.4.0` |
| 识别裁剪图（crops） | 由 CRPD 图像派生 | `scripts/crpd_prepare.py` 生成 |

---

## 6. 计时（延迟）的核验

- 方法：干净环境（无并发任务），单进程顺序推理；端到端取 test 前 150 张图，识别取 400 个裁剪；**重复 3 轮**，合并统计 mean / p50 / p95，并给出 3 轮各自均值的标准差（重复稳定性）；图像预先读入内存，**不含解码、不含网络/服务开销**；ONNX Runtime `CPUExecutionProvider`，默认线程数。
- 原始数据：`results/timing_ours.json`、`results/timing_ext.json`（已并入 `summary.json` 的 `timing_ms`）。
- 重测：`python scripts/measure_timing_ours.py`、`python scripts/measure_timing_ext.py`。
- 组合管线（YOLO26n + ClearLPR）延迟为**估算值**：检测均值 + 2.4 × ClearLPR 单牌均值（CRPD_double 平均 2.4 牌/图），在 `summary.json` 中标注 `"estimated": true`。
- 硬件/依赖差异会改变绝对值，但同一台机器上的相对排序与量级应稳定。

---

## 7. 若复算不一致，优先排查

1. **CRPD 版本/划分不同**：确认使用官方 `CRPD_double` 的 `train/val/test` 划分（test 1102 图 / 2204 牌，clean 2188 牌）；若换用其他划分或重新划分，指标必然不同。
2. **`gt.json` 生成规则**：本仓库把 4 点多边形转外接矩形；若用其他转换方式（如旋转框、不同外扩），端到端 IoU 匹配会变化。
3. **文本归一化**：端到端比较前只保留字母数字（去 `·`、`-`、空格，转大写）；识别 exact 比较直接用原始字符串。
4. **阈值规则**：阈值来自 val 的 F1 最优点（`eval_all.py` / `verify_results.py` 的 `best_f1.conf`），不是固定 0.5。
5. **依赖版本**：见 `env/pip-freeze-*.txt`；onnxruntime / opencv 大版本变化可能带来 1e-3 量级差异。
6. **数据集解压/文件名**：CRPD_double 标注行与图像文件名需一一对应（如 `37_0019.jpg`）。

---

## 8. 总结：这个验证的可信度边界

**能证明的**

- 每个发布的指标都能从仓库内保存的原始预测 + CRPD 标注逐项复算得到（391 项，0 不一致，覆盖主实验与补充实验）。
- 所有图表、表格、日志、原始预测都有 SHA-256 清单，可检出任何后续改动。
- 训练过程、环境版本、阈值选择规则、计时方法全部公开，可按命令重跑。

**不能自动证明 / 需读者自行判断的**

- 指标定义与评测脚本本身是否合理（已给出定义与手动算式，可审查 `metrics.py`）。
- 训练数据与模型的绝对上限（受 CRPD 跨省划分、双层牌 12 张、YOLO 18/30 轮等影响，报告第 14 节、附录 B 与 `README.md` 第 7 节已披露）。
- 单台硬件的延迟数字（已做 3 轮重复，但未做多硬件对比）；补充实验的统计不确定性（已给出 bootstrap 95% CI 与多种子标准差，见报告第 12 节）。
