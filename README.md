# CN-ALPR：中国车牌检测与识别工程

> **方案说明与学术致谢**
>
> 本方案参考了 ECCV 2018 的论文《License Plate Detection and Recognition in Unconstrained Scenarios》（Silva & Jung），吸收了其“检测 → 矫正 → 字符识别”的核心思想；但该思路已针对中国国内车牌场景进行工程落地，**适配国内车牌的整个工程（检测、矫正、识别、规则后处理、训练、部署）均为重新编写与实现，而非直接套用原论文方案**。
>
> 具体而言：本仓库**不包含、不依赖** `sergiomsilva/alpr-unconstrained` 的代码或权重，不使用原论文的 YOLOv2 车辆检测、Darknet、WPOD-Net 或 OCR-Net；检测改为全图车牌检测（YOLO 系列微调），识别改为自研 LPRNet-CN + CTC（中文字符集），并针对国内车牌补充了双层牌拼接、新能源 8 位牌、省份规则、置信度拒识与 ONNX/FastAPI 部署。详见 [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md)。

---

> **English documentation**: validation report [`validation/crpd_double_report.en.md`](validation/crpd_double_report.en.md) · verification guide [`validation/VERIFY.en.md`](validation/VERIFY.en.md) · validation overview [`validation/README.en.md`](validation/README.en.md) · publication notes [`validation/PUBLICATION.en.md`](validation/PUBLICATION.en.md)

---

## 1. 特性

- **全图车牌检测**：去掉“车辆检测”中间阶段，直接检测车牌；支持 YOLOv8 / YOLO11 / YOLO26 等 YOLO 检测模型，也支持 YOLO-pose 四角点模型（透视矫正）。
- **中国车牌专用识别**：LPRNet-CN（轻量 CNN + CTC，4.54M 参数），字符集覆盖 31 个省份简称、24 个字母（去 I/O）、10 个数字、警/学/挂/港/澳/使/领等特殊字符，共 73 类（含 CTC blank）。
- **双层牌处理**：按 2:5 宽度把上下两行拼成一行再识别，避免“只给 2 个字让模型猜省份”的歧义。
- **规则后处理与拒识**：普通 7 位、新能源 8 位（含 D/F 校验）、使馆牌、警/学/挂/港澳等特殊后缀；只做安全的 O→0、I→1 纠正；低置信度或不符合号牌结构的结果进入拒识。
- **ONNX Runtime 推理**：检测与识别均为 ONNX，运行时不需要 PyTorch / TensorFlow / Paddle；支持 CPU / CoreML / CUDA / OpenVINO / TensorRT 等 provider。
- **服务化**：FastAPI `/api/recognize` + 内置网页；命令行 `cn-alpr recognize`；Dockerfile。
- **完整训练链路**：CCPD / CCPD-Green 转换脚本、合成数据生成器、检测训练（Ultralytics）、识别训练（PyTorch + CTC）、ONNX 导出、端到端评估与延迟基准。

## 2. 处理流程

```
输入图片
  └─ 车牌检测（YOLO ONNX，全图直接检测；可选 4 关键点）
       └─ 裁剪 / 透视矫正（有关键点时做单应变换；否则按框裁剪并外扩 4%）
            └─ 双层牌？── 是 → 上下行按 2:5 拼接成一行
            │            否 → 保持单行
            └─ LPRNet-CN（ONNX，CTC 贪心解码）
                 └─ 中国车牌规则：归一化 → 结构校验 → 置信度阈值 → 接受 / 拒识
                      └─ 结构化结果（文本、置信度、颜色、单/双层、类型、框、四角点）
```

> 说明：本工程**没有车辆检测阶段**。现代车牌检测器可以在全图上直接定位车牌；去掉车辆阶段可以避免“漏车 = 漏牌”、摩托车缺失、小目标被车辆框裁掉等问题。

## 3. 快速开始

### 3.1 安装

```bash
cd cn-alpr
python -m venv .venv && source .venv/bin/activate
pip install -e .            # 运行时依赖（推理 + 服务）
# 如需训练/导出/测试：
pip install -r requirements-train.txt
```

要求 Python 3.10+（已在 Python 3.13 / macOS arm64 验证）。仓库自带 `models/` 下的**合成数据演示权重**，可直接跑通；生产使用请按第 6 节在 CCPD / 自采数据上重新训练。

### 3.2 命令行识别

```bash
cn-alpr recognize --image demo/demo_0.jpg --save-annotated demo/out_0.jpg
# 或
python -m cn_alpr recognize --image demo/demo_0.jpg --json
```

### 3.3 启动服务

```bash
cn-alpr serve --host 0.0.0.0 --port 8000
# 或
uvicorn cn_alpr.service:app --host 0.0.0.0 --port 8000
```

浏览器打开 <http://127.0.0.1:8000/> 可直接上传图片；API：

```bash
curl -X POST "http://127.0.0.1:8000/api/recognize?return_image=true" \
  -F "file=@demo/demo_0.jpg"
```

返回示例：

```json
{
  "filename": "demo_0.jpg",
  "width": 640,
  "height": 480,
  "count": 1,
  "accepted": 1,
  "elapsed_ms": 12.3,
  "results": [
    {
      "box": [210.5, 250.0, 380.2, 310.4],
      "quad": [[210.5, 250.0], [380.2, 250.0], [380.2, 310.4], [210.5, 310.4]],
      "text": "晋BYTLH4",
      "raw_text": "晋BYTLH4",
      "confidence": 0.943,
      "color": "yellow",
      "color_confidence": 0.81,
      "plate_kind": "standard",
      "layer": "double",
      "accepted": true,
      "reason": "ok",
      "detector_score": 0.92,
      "class_id": 1
    }
  ],
  "annotated_image": "<base64 JPEG>"
}
```

### 3.4 Docker

```bash
docker build -t cn-alpr .
docker run --rm -p 8000:8000 cn-alpr
```

## 4. 演示权重与指标（重要：仅合成数据）

仓库自带权重仅用于**跑通工程 / 冒烟测试 / 演示**，训练数据全部由 `training/synthesize.py` 生成（800 张训练场景 + 4000 张识别裁剪），**不代表真实场景精度**：

| 项目 | 结果 | 口径 |
|---|---|---|
| 检测模型 | YOLO26n，ONNX 9.3 MB | 合成验证集 80 图 / 84 牌：P=0.996，R=1.0，mAP50=1.0，mAP50-95=0.998 |
| 识别模型 | LPRNet-CN，ONNX 17 MB | 识别验证集 400 条：89.25%（含场景裁剪与干净裁剪） |
| 端到端 | 84/84 检出，84/84 通过规则 | 合成验证集 80 图 / 84 牌：整牌准确 68/84 = **80.95%**；整图全对 64/80 = 80.0% |
| 延迟 | 平均约 9 ms / P95 约 11–14 ms（单张 640×480，M4 Max CPU，ONNX Runtime CPU；随图片与运行波动） | 端到端检测 + 识别 + 后处理，不含图片解码 |
| 错误类型 | 绝大多数是**省份简称混淆**（如 陕/赣、甘/鲁、沪/浙），字母与数字基本正确 | 合成小图、低分辨率、透视/模糊导致 |

> 合成数据上的错误集中在省份字符，是因为演示场景中的车牌较小（宽 96–210 px）、省份字只有十几像素；这正说明真实场景必须用 CCPD/自采数据训练，并保证车牌分辨率。**不要把上述数字当作真实场景指标。**

> 真实场景验证见下一节：在 **CRPD_double** 真实道路监控数据集上的完整验证（检测 / 端到端 / 识别 / 延迟 / 与 HyperLPR3、FastALPR、ClearLPR、传统 CV 的横向对比）。

## 5. 真实数据验证（CRPD_double）

在真实道路监控数据集 **CRPD_double**（train 4000 图 / 7999 牌，val 1000 / 1997，test 1102 / 2204，中小目标为主）上完成了全流程验证：检测 / 端到端 / 识别（oracle）/ 效率四类指标，与 HyperLPR3、FastALPR、传统 CV、ClearLPR 及本仓库演示权重横向对比。

- 完整报告：[`validation/crpd_double_report.md`](validation/crpd_double_report.md)（English: [`crpd_double_report.en.md`](validation/crpd_double_report.en.md)）
- 验证说明与复现步骤：[`validation/README.md`](validation/README.md)（English: [`README.en.md`](validation/README.en.md)）
- **如何核验（是否真实结果）**：[`validation/VERIFY.md`](validation/VERIFY.md)（English: [`VERIFY.en.md`](validation/VERIFY.en.md)）— 证据链、文件 SHA-256 清单、指标独立复算脚本（`validation/scripts/verify_results.py`，391 项指标 0 不一致）
- 投稿与发布说明（可用性声明、许可合规、AI 使用声明、投稿检查清单）：[`validation/PUBLICATION.md`](validation/PUBLICATION.md)（English: [`PUBLICATION.en.md`](validation/PUBLICATION.en.md)）· 参考文献 [`validation/references.bib`](validation/references.bib)
- 全部表格与图表：[`validation/results/tables.md`](validation/results/tables.md)、`validation/figures/01–21`（22 个图）
- 证据文件：原始预测 `validation/results/raw/`、训练日志 `validation/logs/`、环境与依赖 `validation/env/`、校验和 `validation/MANIFEST.sha256`

**测试集结果摘要**（CRPD_double test，1102 图 / 2204 牌）

| 维度 | 方法 | 关键指标 |
|---|---|---|
| 检测 | **YOLO26n 微调（本工程）** | AP50 **0.983** / AP75 0.970 / AP50:95 0.804 / F1 0.964 |
| 检测（对照） | HyperLPR3 检测头（zero-shot） | AP50 0.948 / AP50:95 0.675 / F1 0.920 |
| 检测（对照） | FastALPR 检测器（zero-shot） | AP50 0.903 / AP50:95 0.574 / F1 0.875 |
| 检测（对照） | 传统 CV（HSV + 形态学 + 轮廓） | AP50 0.470 / AP50:95 0.285 / F1 0.591 |
| 检测（对照） | 本仓库演示权重（合成数据 zero-shot） | AP50 0.039 / F1 0.138 |
| 端到端（IoU>0.6 且文本全对） | **YOLO26n 微调 + ClearLPR** | P 0.866 / R 0.979 / **F1 0.919** |
| 端到端 | HyperLPR3（zero-shot） | P 0.766 / R 0.964 / F1 0.854 |
| 端到端 | **CN-ALPR 微调管线（YOLO26n + LPRNet-CN）** | P 0.558 / R 0.952 / F1 0.703 |
| 端到端 | 本仓库演示权重 | F1 0.012 |
| 识别（oracle 裁剪，clean n=2188） | ClearLPR（CCPD+CBLPRD） | 92.2% / CER 0.016 |
| 识别（oracle 裁剪） | **LPRNet-CN 微调（32×128，本工程）** | 58.2% / CER 0.063 |
| 识别（oracle 裁剪） | 本仓库演示权重 | 4.0% / CER 0.359 |
| 延迟（M4 Max CPU，ONNX RT，3 轮均值） | **CN-ALPR 微调管线** | 17.85 ms/图（HyperLPR3 22.78 ms；YOLO26n+ClearLPR 估算 13.3 ms） |

**验证结论要点**

1. **演示权重不可直接用于真实场景**（检测 AP50 0.039、端到端 F1 0.012、识别 4.0%）；经少量真实数据微调后，检测端达到 SOTA 级（AP50 0.983，超过 HyperLPR3 检测头），端到端 F1 提升到 0.703。
2. **瓶颈在识别器的省份覆盖，而非检测或架构**：端到端错误中 95% 是"框对了但字认错"；914 个识别错误里 826 个（90.4%）是省份字符错。原因是 **CRPD 官方划分按区域分组、test 省份与 train 不重叠**（train 川牌占 60.4%，云/桂/宁/沪/赣/渝在 train 几乎为 0），LPRNet-CN 微调后川牌 92.4% vs 非川牌 22.0%。把识别器换成省份覆盖更全的 ClearLPR，同一检测器端到端 F1 即从 0.703 → 0.919。
3. **拒识改进**：整牌平均置信度几乎不校准；改用省份字符熵 `h0≤0.1` 可在 60.1% 覆盖率下达到 87.4% 准确率（不拒识 58.2%），可直接落地为"低置信度转人工/多帧投票"。
4. **改进优先级**：① 用省份/类型均衡的识别数据重训（`validation/scripts/crpd_single_crops.py` 已提供从 CRPD_single 均衡抽样 4912 张裁剪的脚本）；② 换/蒸馏省份覆盖更全的识别器；③ 省份熵拒识 + 多帧投票；④ 补双层牌/白牌/黄牌数据。
5. **同分布对照**（报告第 10 节）：官方跨省划分把识别率压低约 37 个百分点——在 train 留出的同省 test_in（800 图 / 1600 牌）上重训的 LPRNet 达 91.74%（川 90.5% / 非川 93.6%），跨省官方 test 仅 54.39%；检测 AP50 0.984（跨省 0.983），端到端 F1 0.907（跨省 0.703）。
6. **CRPD_single 跨数据集**（报告第 11 节）：检测 AP50 0.990 泛化良好，识别掉到 19.5%（桂 14.6% / 云 4.5%）；ClearLPR 93.3%；端到端 HyperLPR3 F1 0.898 > YOLO26n+ClearLPR 0.885 > cn-alpr 微调 0.278。
7. **稳健性**（报告第 12 节）：LPRNet 三个 seed 56.86% ± 1.29pp；配对 bootstrap 95% CI 下主结论差距均不重叠（hybrid F1 0.919 [0.911,0.928] vs HyperLPR3 0.854 [0.843,0.865]）；裁剪 margin=0.04 最优；多轮延迟 17.85±0.28 ms vs 22.78±1.06 ms。

> 说明：CRPD 官方划分为跨省泛化评测，微调模型的 test 数字偏保守；该结论与局限详见报告第 1.2、10 节。

## 6. 训练自己的模型（推荐：CCPD + 自采数据）

### 6.1 准备 CCPD 数据

```bash
python scripts/prepare_ccpd.py --ccpd-dir /data/CCPD2019 --out-dir data/ccpd --limit 30000
# CCPD2020 绿牌可单独再跑一次，输出到 data/ccpd_green，或把两个目录合并后一起转换
```

输出：

```
data/ccpd/
├── det/images/{train,val}/*.jpg
├── det/labels/{train,val}/*.txt     # YOLO 格式，class 0 = 车牌
├── det/data.yaml
├── rec/images/{train,val}/*.jpg     # 按四角点透视矫正后的车牌裁剪
├── rec/labels.csv                   # path,text,split
├── rec/charset.json
└── stats.json
```

CCPD 文件名解析（`area-tilt-bbox-quad-number-brightness-blurriness.jpg`）、四角点顺序（右下→左下→左上→右上）与字符下标解码均在 `training/ccpd.py` 中实现；支持 7 位普通牌与 8 位新能源绿牌。

### 6.2 训练检测器

```bash
python training/train_detector.py \
  --data data/ccpd/det/data.yaml \
  --model yolo26s.pt \          # 也可用 yolov8s.pt / yolo11s.pt；边缘场景可用 n 版本
  --imgsz 640 --epochs 60 --batch 32 --device mps \
  --name ccpd_det \
  --out-pt models/plate_detector.pt \
  --export-onnx models/plate_detector.onnx
```

> 生产建议：`imgsz=640`（小目标更稳）；数据量 2 万张以上；根据验证集 mAP50-95 与困难子集（倾斜、模糊、夜间）调参。训练完成后把 `models/plate_detector_meta.json` 里的 `class_names`/`num_classes` 同步到配置；使用 CCPD 转换脚本产出的单类模型时，可直接改用 `configs/ccpd.yaml`（`num_classes: 1, class_names: [plate]`，双层牌由宽高比判定）。

### 6.3 训练识别器

```bash
python training/train_recognizer.py \
  --labels data/ccpd/rec/labels.csv \
  --out models/lprnet.pt \
  --meta-out models/lprnet_meta.json \
  --epochs 60 --batch-size 128 --lr 0.0015 --img-height 32 --img-width 128 \
  --device auto --export-onnx models/lprnet.onnx
```

- 训练使用 CTC 损失 + 贪心解码验证整牌准确率；自动保存验证集最优 checkpoint。
- 支持 `--init models/lprnet.pt` 从已有 checkpoint 初始化权重（微调/继续训练），例如在 CRPD_double 上微调时即用此方式从合成权重初始化。
- 当前 PyTorch 在 MPS 上 `CTCLoss(zero_infinity=True)` 存在梯度 NaN 问题，脚本已改用 `zero_infinity=False` 并对非有限 loss 做跳过保护。
- 训练完成后确认 `models/lprnet_meta.json` 的 `charset` 与 `img_height/img_width` 与 ONNX 输入一致。

### 6.4 无 CCPD 时跑通合成数据（本仓库演示权重的生成方式）

```bash
python -m training.synthesize --out data/synthetic \
  --scenes-train 800 --scenes-val 80 --rec-train 4000 --rec-val 400 --seed 42

python training/train_recognizer.py --labels data/synthetic/rec/labels.csv \
  --out models/lprnet.pt --meta-out models/lprnet_meta.json \
  --epochs 55 --batch-size 64 --lr 0.0015 --device auto --seed 42 \
  --export-onnx models/lprnet.onnx

python training/train_detector.py --data data/synthetic/det/data.yaml \
  --model yolo26n.pt --imgsz 416 --epochs 20 --batch 16 --device mps \
  --out-pt models/plate_detector.pt --export-onnx models/plate_detector.onnx
```

### 6.5 评估与基准

```bash
python scripts/evaluate.py --dataset data/synthetic --split val
python scripts/benchmark.py --images demo --runs 20
```

## 7. 配置说明（`configs/default.yaml`）

| 配置 | 说明 |
|---|---|
| `detector.model_path` | 检测 ONNX 路径 |
| `detector.input_size` | 输入尺寸（需为 32 的倍数；默认 416，生产建议 640） |
| `detector.num_classes` / `class_names` | 类别数/名称；单类模型设为 `1 / [plate]` |
| `detector.output_format` | `auto` / `v8`（YOLOv8/11/26 detect）/ `end2end`（NMS-free 输出） |
| `detector.keypoints` | `0` 或 `4`（YOLO-pose 四角点） |
| `detector.providers` | `cpu` / `coreml` / `cuda` / `openvino` / `tensorrt` |
| `detector.double_layer_aspect` | 单类模型下，宽高比小于该值按双层牌处理（默认 2.0） |
| `recognizer.img_height/img_width` | 识别输入尺寸；以 ONNX 静态输入为准，元数据兜底 |
| `recognizer.double_layer_split` | 是否启用双层牌 2:5 拼接 |
| `rules.min_confidence` | 整牌平均字符置信度阈值（默认 0.80） |
| `rules.require_valid_pattern` | 是否强制号牌结构合法（默认 true） |
| `rules.crop_margin` | 检测框外扩比例（默认 0.04） |

## 8. 项目结构

```
cn-alpr/
├── cn_alpr/                 # 运行时包
│   ├── charset.py           # 中国车牌字符集（73 类，含 blank）
│   ├── plate_rules.py       # 归一化、结构校验、拒识
│   ├── ctc.py               # CTC 贪心解码 / 概率工具
│   ├── image_ops.py         # letterbox、NMS、透视矫正、颜色估计、双层牌切分/拼接
│   ├── detector.py          # ONNX YOLO 检测（v8/pose/end2end 输出解析）
│   ├── recognizer.py        # ONNX LPRNet 识别
│   ├── pipeline.py          # 检测 → 裁剪/矫正 → 识别 → 规则
│   ├── visualize.py         # 中文标注绘制
│   ├── service.py           # FastAPI 服务 + 内置网页
│   └── cli.py               # 命令行入口
├── training/
│   ├── ccpd.py              # CCPD 文件名/四角点解析
│   ├── synthesize.py        # 合成中国车牌场景与识别数据
│   ├── lprnet.py            # LPRNet-CN 网络
│   ├── rec_dataset.py       # 识别数据集与 CTC collate
│   ├── train_recognizer.py  # 识别训练 + ONNX 导出
│   ├── train_detector.py    # YOLO 检测训练 + ONNX 导出
│   └── export_onnx.py       # 识别 checkpoint → ONNX
├── scripts/
│   ├── prepare_ccpd.py      # CCPD → YOLO + LPRNet 数据
│   ├── evaluate.py          # 端到端评估
│   └── benchmark.py         # 延迟基准
├── tests/                   # 32 个单元测试（规则/CTC/输出解析/CCPD/合成/流水线/API）
├── configs/default.yaml
├── models/                  # 演示权重（ONNX + meta + pt）
├── demo/                    # 演示图片与标注结果
├── docs/                    # 架构、学术致谢、训练文档
├── validation/              # 真实数据验证：CRPD_double 报告、图表、结果表、原始输出、评测脚本
│   ├── crpd_double_report.md / .en.md   # 验证报告（中文 / English）
│   ├── README.md / README.en.md         # 验证说明与复现步骤（中文 / English）
│   ├── VERIFY.md / VERIFY.en.md         # 独立核验指南（证据链 / 复算 / 重跑）
│   ├── PUBLICATION.md / .en.md          # 投稿材料：可用性声明、许可合规、归属、AI 使用声明、检查清单
│   ├── references.bib       # 参考文献 BibTeX
│   ├── MANIFEST.sha256      # 数据类文件 SHA-256 清单
│   ├── figures/             # 22 个图（编号 01–21，含 10b）
│   ├── results/             # summary*.json / tables.md / 主表 CSV / raw 原始预测
│   ├── logs/                # 训练日志与逐轮指标
│   ├── env/                 # 环境、依赖版本、计时口径
│   ├── scripts/             # 数据准备、推理、评测、核验、出图、计时脚本
│   └── configs/             # 微调权重推理配置模板
├── Dockerfile
└── pyproject.toml
```

## 9. 与 ECCV 2018 原论文方案的关系

| 环节 | 原论文（2018） | 本工程（CN-ALPR） |
|---|---|---|
| 车辆检测 | YOLOv2（Darknet）先检车 | **移除**，全图直接检车牌 |
| 车牌检测 | WPOD-Net 回归仿射参数，240×80 矫正 | YOLO 检测（YOLOv8/11/26 微调；可选四角点）+ 框裁剪/透视矫正 |
| 识别 | 改进 YOLO 的 OCR-Net，7 位拉丁字符 | 自研 **LPRNet-CN + CTC**，中国车牌 73 类字符集 |
| 双层牌 | 不支持 | 上下行 2:5 拼接成一行识别 |
| 后处理 | 无（仅阈值） | 中国车牌结构校验、新能源 8 位、特殊后缀、O/0 与 I/1 纠正、拒识 |
| 部署 | Python 2.7 + Darknet + TensorFlow | Python 3 + ONNX Runtime + FastAPI |
| 代码/权重 | 原论文实现与权重 | **全部重新编写/重新训练**，不含原仓库代码或权重 |

更详细的致谢与边界说明见 [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md)，架构设计见 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)，训练细节见 [`docs/TRAINING.md`](docs/TRAINING.md)，真实数据验证见 [`validation/crpd_double_report.md`](validation/crpd_double_report.md)。

## 10. 已知限制

1. **演示权重不是生产模型**：仅用合成数据训练，真实照片（尤其夜间、逆光、遮挡、远距离）效果会明显下降；生产必须用 CCPD + 自采数据重新训练。
2. **省份字符仍是最容易错的部分**：CRPD_double 验证中 90.4% 的识别错误是省份字符错，且模型对训练集未覆盖的省份准确率会断崖式下跌（川牌 92.4% vs 非川牌 22.0%）。真实场景建议：训练数据按省份/车牌类型均衡、保证车牌宽度 ≥ 100–120 px、使用省份熵拒识（见 `validation/` 报告第 7 节）或多帧投票。
3. **双层牌假设上下行为 2+5 布局**（大型车常见布局）；其他布局需扩展 `splice_double_layer` 的比例或训练专用模型。
4. **未内置摩托车/低速车等特殊牌型的专用检测类**；可在检测训练时增加类别并在 `class_names` 中配置。
5. **颜色估计是 HSV 启发式**，只作为辅助信息，不参与字符识别与合法性判定。
6. **许可证**：本工程代码为 MIT；训练/导出脚本使用 Ultralytics YOLO（AGPL-3.0 或商业许可），自训练/导出的 YOLO 模型可能受 AGPL-3.0 约束；闭源商用前请评估或替换为许可兼容的检测器（如 YOLOX、RT-DETR、PaddleDetection 等）。
7. **隐私合规**：车牌与车辆轨迹属于个人信息，采集、存储、传输请遵守《个人信息保护法》等法规；使用云端 API/VLM 时注意数据出境合规。
