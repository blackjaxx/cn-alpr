# 训练与评估指南

本工程提供两条训练路径：

1. **生产路径（推荐）**：CCPD / CCPD-Green + 自采真实数据；
2. **演示/冒烟路径**：`training/synthesize.py` 生成合成中国车牌数据（仓库自带权重即由此训练）。

两条路径使用同一套训练脚本与输出格式。

---

## 1. 数据

### 1.1 CCPD / CCPD-Green

CCPD 文件名格式（7 段，`-` 分隔）：

```
area-tilt-bbox-quad-number-brightness-blurriness.jpg
例：025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg
```

- `bbox`：`x1&y1_x2&y2`
- `quad`：4 个顶点，顺序为 **右下、左下、左上、右上**（CCPD 官方说明从右下角开始）；本工程转为 `左上、右上、右下、左下` 后做透视矫正。
- `number`：字符下标，7 位（普通牌）或 8 位（CCPD-Green 新能源牌）；下标到字符的映射见 `training/ccpd.py` 的 `CCPD_PROVINCES/CCPD_ALPHABETS/CCPD_ADS`。

转换：

```bash
python scripts/prepare_ccpd.py --ccpd-dir /data/CCPD2019 --out-dir data/ccpd --limit 30000
# 可选：--symlink 节省磁盘；--val-ratio 0.05；--seed 42
```

输出结构：

```
data/ccpd/
├── det/
│   ├── images/{train,val}/*.jpg
│   ├── labels/{train,val}/*.txt      # class 0, cx cy w h（归一化）
│   └── data.yaml                     # nc: 1, names: {0: plate}
├── rec/
│   ├── images/{train,val}/*.jpg      # 四角点透视矫正后的 160×48 裁剪
│   ├── labels.csv                    # path,text,split
│   └── charset.json
└── stats.json
```

注意：
- 检测训练使用 **bbox（轴对齐框）**，与推理时检测器输出一致；识别训练使用 **quad 透视矫正**，与推理时“检测框裁剪 + 识别”略有差异，因此识别数据里还应加入“从原图按 bbox 裁剪”的样本（见 1.2 的自采数据建议）。
- CCPD-Green 建议单独转换后与 CCPD2019 合并 `labels.csv` 和 `images`，或在训练时混合采样。
- 转换脚本会跳过文件名不合法/无法解码的图片，统计写入 `stats.json`。

### 1.2 自采数据（强烈建议）

真实部署必须加入目标场景数据，否则域差距会显著拉低准确率。建议：

- 至少 500–1000 张目标相机、目标场景的图片（白天/夜间/雨雾、近/中/远、蓝/黄/绿/白/黑、单/双层、摩托/汽车）；
- 检测标注：车牌框（YOLO 格式），可选 4 角点（若使用 pose 模型）；
- 识别标注：按检测框裁剪出的车牌图 + 文本（`path,text,split`），并保留 10%–20% 作为困难验证集；
- 对双层牌，直接使用整块双层牌图作为识别样本不适用于当前 LPRNet（它按单行训练），应使用 `cn_alpr.image_ops.splice_double_layer` 生成“2:5 拼接图”作为识别样本，标签为完整 7 位文本；
- 合成数据可补长尾（生僻省份、特殊后缀、模糊/低分辨率），但必须用真实数据做验证集，不能用合成验证集报告线上精度。

### 1.3 合成数据（演示/CI）

```bash
python -m training.synthesize --out data/synthetic \
  --scenes-train 800 --scenes-val 80 --rec-train 4000 --rec-val 400 --seed 42
```

- 支持蓝/黄/绿新能源/白/黑/双层黄牌；随机省份/字母/数字/特殊后缀；
- 场景包含随机背景、简化车身、旋转/透视/模糊/亮度/噪声/低分辨率；
- 识别样本包含两类：**场景按检测框裁剪**（贴近推理分布）与**干净渲染 + 强增强**；
- 生成 `det/annotations.csv`（image,split,class_id,x1,y1,x2,y2,text,layer,kind），供 `scripts/evaluate.py` 计算端到端指标；
- 合成数据仅用于跑通工程与演示，**不能代表真实场景精度**。

---

## 2. 检测训练（YOLO）

```bash
python training/train_detector.py \
  --data data/ccpd/det/data.yaml \
  --model yolo26s.pt \
  --imgsz 640 --epochs 60 --batch 32 --device mps \
  --name ccpd_det \
  --out-pt models/plate_detector.pt \
  --export-onnx models/plate_detector.onnx
```

要点：

- 模型：生产建议 `yolo26s.pt` 或 `yolov8s.pt`；边缘可用 `yolo26n.pt`；演示权重为 `yolo26n.pt` + `imgsz=416`。
- 输入尺寸：`640` 对小目标更稳；若车牌在图中很小，可提高输入或使用 P2 小目标头。
- 类别：CCPD 转换脚本输出单类 `plate`；合成数据输出 `single` / `double` 两类。使用单类模型时，把 `configs/default.yaml` 改为 `num_classes: 1, class_names: [plate]`，双层牌将由宽高比 `< double_layer_aspect` 判定。
- 导出：脚本自动导出 ONNX（opset 17，simplify，静态 batch=1），并写 `models/plate_detector_meta.json`。
- 输出布局：YOLOv8/11/26 detect 通常为 `(1, 4+nc, N)`；端到端/pose 模型由 `cn_alpr/detector.py` 自动识别（如遇歧义，在配置里显式指定 `output_format` 与 `keypoints`）。
- 设备：macOS 用 `mps`，NVIDIA 用 `cuda:0`，无 GPU 用 `cpu`；`workers=0` 在 macOS 上更稳。

---

## 3. 识别训练（LPRNet-CN）

```bash
python training/train_recognizer.py \
  --labels data/ccpd/rec/labels.csv \
  --out models/lprnet.pt \
  --meta-out models/lprnet_meta.json \
  --epochs 60 --batch-size 128 --lr 0.0015 \
  --img-height 32 --img-width 128 --device auto \
  --export-onnx models/lprnet.onnx
```

### 3.1 网络

- 输入 `3×32×128`（可配置；高度需能被 32 整除，宽度决定时间步 `T=W/4`）；
- 5 个卷积阶段，宽度下采样 4 倍、高度下采样到 1；输出 `(B, T, C)` logits；
- 无 RNN，4.54M 参数；CTC blank=0；
- 字符集默认 73 类（含 blank），可用 `--charset` 指定自定义 JSON。

### 3.1.1 从已有 checkpoint 微调（`--init`）

`train_recognizer.py` 支持 `--init <ckpt>` 从已有 checkpoint 初始化权重（只加载 `state_dict`，优化器与轮数重新开始），适用于在真实数据上微调演示权重或继续训练：

```bash
python training/train_recognizer.py \
  --labels data/ccpd/rec/labels.csv \
  --init models/lprnet.pt \
  --out models/lprnet_ft.pt --meta-out models/lprnet_ft_meta.json \
  --img-height 32 --img-width 128 --epochs 24 --batch-size 128 --lr 0.0005 \
  --device auto --export-onnx models/lprnet_ft.onnx
```

> 建议微调学习率比从头训练小一个量级（如 5e-4）；输入尺寸应与数据中车牌框的实际分辨率匹配（CRPD_double 框高中位 37 px，32×128 优于 48×160）。完整示例见 [`validation/README.md`](../validation/README.md)。

### 3.2 训练细节

- 损失：`nn.CTCLoss(blank=0, zero_infinity=False)`；
  > 注意：当前 PyTorch 2.16 在 CPU/MPS 上 `zero_infinity=True` 可能出现梯度 NaN，本脚本已关闭并对非有限 loss 跳过。
- 优化器：AdamW（lr=1.5e-3，weight_decay=1e-4）+ CosineAnnealingLR；
- 增强：亮度/对比度、旋转 ±4°、轻微仿射、模糊、噪声；数据准备阶段还有场景裁剪、外扩边、透视、低分辨率退化；
- 验证：每轮计算验证集整牌准确率（exact match），保存最优 checkpoint；
- 导出：静态 batch=1 ONNX（opset 17），验证输出形状 `(1, T, C)`；同时写 `lprnet_meta.json`（charset、blank、输入尺寸、val_acc）。

### 3.3 常见问题

| 现象 | 原因/处理 |
|---|---|
| loss=NaN | 检查是否误用 `zero_infinity=True`；检查 log_probs 维度是否为 `(T, B, C)`（本工程用 `log_softmax(logits, -1).permute(1,0,2)`）；降低 lr |
| 验证准确率低但训练 loss 低 | 过拟合/域差距；增加真实数据、增强、正则；确认验证集与训练集无重复 |
| 某些字符总是错 | 字符集顺序/标签含字符集外字符；检查 `lprnet_meta.json` 与 `labels.csv` |
| ONNX 输出形状不符 | 检查 `img_height/img_width` 与 `lprnet_meta.json`；重新导出 |
| MPS 报错 | 用 `--device cpu`；或确认 `resolve_device` 已回退 |

---

## 4. 评估

### 4.1 端到端（合成/带标注数据）

```bash
python scripts/evaluate.py --dataset data/synthetic --split val
```

指标：

- 检测：按 IoU≥0.5 贪心匹配的 TP/FP/FN、precision、recall；
- 识别：通过规则校验的整牌文本与 GT 文本的多重集合匹配（整牌 exact match）；
- 整图全对：一张图内所有车牌文本都与 GT 一致；
- 拒识原因分布、平均/P95 延迟。

### 4.2 本仓库演示权重结果（合成验证集，80 图 / 84 牌）

| 指标 | 结果 |
|---|---|
| 检测 | 84/84 检出；P=0.996，R=1.0，mAP50=1.0，mAP50-95=0.998（YOLO 验证口径） |
| 规则通过 | 84/84 |
| 整牌准确 | 68/84 = **80.95%** |
| 整图全对 | 64/80 = 80.0% |
| 延迟（M4 Max CPU） | 平均 8.8 ms，P95 10.5 ms（640×480 单图） |
| 主要错误 | 省份简称混淆（小图/低分辨率导致），字母数字基本正确 |

> 再次强调：以上是**合成数据**结果，不能作为真实场景精度。真实场景请在 CCPD + 自采数据上重新训练并评估。

### 4.2.1 真实数据验证（CRPD_double）

在真实道路监控数据集 CRPD_double 上的完整验证（检测 / 端到端 / 识别 / 延迟，与 HyperLPR3、FastALPR、传统 CV、ClearLPR 横向对比）见 [`validation/crpd_double_report.md`](../validation/crpd_double_report.md) 与 [`validation/README.md`](../validation/README.md)。关键数字：微调 YOLO26n 检测 AP50 0.983 / F1 0.964；CN-ALPR 微调管线端到端 F1 0.703（R 0.952）；识别 oracle 整牌准确率 58.2%（受 CRPD 官方划分跨省影响：川牌 92.4% vs 非川牌 22.0%）；单图延迟 17.6 ms（M4 Max CPU）。

### 4.3 生产验收建议

- 测试集：≥1000 张目标场景图，分层覆盖白天/夜间/雨雾、近/中/远、各车牌类型、单/双层、摩托/汽车；
- 指标：整牌 exact match（主）、字符准确率、检测召回、误接受率（错牌通过）、拒识率、P95 延迟；
- 参考目标（按业务调整）：近场/出入口整牌 ≥97%，中远距离 ≥90%，错牌放行 ≤0.5%，拒识率 ≤5%；
- 监控：置信度分布、拒识原因分布、按车牌类型/场景分桶的准确率；低置信度样本进入人工/VLM 复核与再训练闭环。

---

## 5. 生产化清单

1. 用 CCPD2019 + CCPD2020 + 自采数据训练；保留独立困难验证集；
2. 检测输入 640，必要时用四角点 pose 模型；
3. 识别训练加入场景裁剪样本；对双层牌使用 2:5 拼接样本；
4. 校准 `rules.min_confidence`（用验证集画 risk-coverage 曲线，而不是拍脑袋）；
5. 导出 ONNX 后用 `scripts/benchmark.py` 测目标硬件 P95 延迟；
6. 服务化：FastAPI/Triton、批处理、队列、超时与降级；
7. 视频场景：加跟踪（ByteTrack/BoT-SORT）与多帧投票；
8. 合规：数据脱敏、访问控制、日志审计、模型与许可清单。
