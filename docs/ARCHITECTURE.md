# 架构设计

## 1. 目标与约束

- **目标场景**：中国大陆车牌（蓝/黄/绿新能源/白/黑、单/双层、警/学/挂/港澳/使领等）。
- **运行环境**：CPU 可跑、ONNX Runtime 统一推理、FastAPI 服务化；训练可选用 PyTorch/Ultralytics。
- **工程原则**：
  1. 运行时只依赖 ONNX Runtime，不依赖 PyTorch/TensorFlow/Paddle；
  2. 检测与识别解耦，均可单独替换；
  3. 规则后处理与拒识显式化，不“猜牌”；
  4. 所有指标必须注明数据口径，合成数据结果不能冒充真实场景。

## 2. 模块与职责

```
cn_alpr/
├── charset.py      字符集常量与 JSON 读写（73 类，blank=0）
├── plate_rules.py  归一化 / 号牌结构校验 / 接受或拒识
├── ctc.py          softmax、CTC 贪心解码、置信度
├── image_ops.py    letterbox、NMS、透视矫正、裁剪、颜色估计、双层牌切分/拼接
├── detector.py     OnnxYoloDetector：ONNX 推理 + 输出解析 + NMS
├── recognizer.py   OnnxLprnetRecognizer：预处理 + ONNX 推理 + CTC 解码
├── pipeline.py     PlatePipeline：检测 → 裁剪/矫正 → 识别 → 规则 → PlateResult
├── visualize.py    中文标注绘制（PIL 字体）与 base64 编解码
├── service.py      FastAPI：/、/health、/api/recognize
└── cli.py          命令行：recognize / serve / info
```

训练侧：

```
training/
├── ccpd.py              CCPD 文件名解析、四角点顺序、字符下标解码、YOLO 标签
├── synthesize.py        合成车牌渲染、场景合成、识别裁剪增强、数据集构建
├── lprnet.py            LPRNet-CN 网络（4.54M 参数）
├── rec_dataset.py       labels.csv 读取、在线增强、CTC collate
├── train_recognizer.py  CTC 训练、验证、checkpoint、ONNX 导出
├── train_detector.py    Ultralytics YOLO 训练、ONNX 导出
└── export_onnx.py       checkpoint → ONNX + meta
```

## 3. 推理数据流

### 3.1 检测

1. 输入 BGR 图（任意尺寸）。
2. `letterbox` 到模型输入（默认 416×416，stride 32），记录缩放比 `r` 与左上填充 `(pad_x, pad_y)`。
3. BGR→RGB，`/255`，NCHW，batch=1。
4. ONNX 输出解析：
   - **v8 风格**：`(1, 4+nc, N)` 或 `(1, N, 4+nc)`，前 4 维 `cx,cy,w,h`（letterbox 像素坐标），后 `nc` 维类别分数；
   - **pose 风格**：`(1, 4+nc+2k, N)`，`k=4`，最后 8 维为 4 个角点的 `(x,y)`；
   - **end2end**：`(1, N, 6)`，`[x1,y1,x2,y2,score,cls]`，已做 NMS。
5. 分数阈值、坐标反变换、裁剪到原图、类别无关 NMS、`max_detections`。
6. 输出 `Detection(box, score, class_id, keypoints)`。

### 3.2 裁剪 / 矫正

- 有 4 个关键点：`order_quad_points` 排成 左上/右上/右下/左下 → `warp_plate` 透视变换到 `160×48`（双层牌 `160×96`）。
- 只有框：`crop_box` 外扩 4%（可配置）。
- 颜色估计：HSV 像素占比 → `blue/yellow/green/white/black/unknown`，只作辅助信息。
- 层数判断：类别名为 `double` → 双层；单类模型下宽高比 `< double_layer_aspect`（默认 2.0）→ 双层。

### 3.3 识别

- 单行牌：BGR→RGB → resize 到 `128×32` → `(x/255-0.5)/0.5` → NCHW → ONNX → `(1, 32, 73)` logits → softmax → CTC 贪心解码。
- 双层牌：`split_double_layer` 在 30%–70% 高度找行灰度标准差最小的位置切分 → 上行按 2/7 宽度、下行按 5/7 宽度缩放到 48 高 → 水平拼接为 `160×48` → 按普通 7 位牌识别。
- 置信度：CTC 合并重复并去 blank 后，每个输出字符对应时间步最大概率的**均值**（比取 max 更保守）。

### 3.4 规则与拒识

`postprocess_plate` 顺序：

1. `normalize_text`：NFKC、大写、去分隔符、O→0、I→1；
2. `validate_plate`：普通 7 位 / 新能源 8 位（含 D/F）/ 使馆牌 / 特殊后缀；
3. 置信度 `< min_confidence` → `low_confidence`；
4. 结构不合法 → 具体原因（`invalid_length`、`invalid_province`、`invalid_charset`、`new_energy_missing_df` 等）；
5. 通过 → `accepted=True, reason="ok"`。

> 拒识的结果仍会返回 `text` 与 `raw_text`，方便人工复核、VLM 兜底或后续多帧投票。

## 4. 关键设计决策

| 决策 | 选择 | 理由 |
|---|---|---|
| 是否保留车辆检测 | 不保留 | 全图车牌检测更直接；避免漏车/摩托车/小目标问题；少一个模型与延迟 |
| 检测模型 | YOLO 系列（默认配置支持 YOLOv8/11/26、pose、end2end） | 生态成熟、ONNX 导出方便、边缘友好 |
| 车牌矫正 | 四角点透视（可选）；无关键点时框裁剪 | 透视比仿射更准确；无关键点模型也能工作 |
| 识别模型 | LPRNet-CN（CNN+CTC） | 轻量、无 RNN、ONNX 友好；4.54M 参数，CPU 毫秒级 |
| 双层牌 | 2:5 拼接成一行 | 单独识别 2 字上行省份歧义极大；拼接后利用完整序列上下文 |
| 置信度 | 字符平均概率 | 简单、可解释、便于设阈值；比 max 保守 |
| 规则 | 严格结构 + 安全混淆纠正 + 拒识 | 降低错牌放行；中国车牌不使用 I/O，可安全映射 |
| 运行时 | ONNX Runtime | 不依赖训练框架；CPU/CoreML/CUDA/OpenVINO/TensorRT 可切换 |
| 服务 | FastAPI + 内置 HTML | 零前端构建；`run_in_threadpool` 避免阻塞事件循环 |
| 许可 | 代码 MIT；训练依赖 Ultralytics AGPL | 明确边界；商用需评估或替换检测器 |

## 5. 接口

### 5.1 Python

```python
from cn_alpr.config import load_config
from cn_alpr.pipeline import PlatePipeline
import cv2

cfg = load_config()
pipe = PlatePipeline.from_config(cfg)
img = cv2.imread("demo/demo_0.jpg")
for r in pipe.recognize(img):
    print(r.to_dict())
```

### 5.2 HTTP

- `GET /health`：服务与模型状态；模型缺失时返回 503 + `degraded`。
- `POST /api/recognize?return_image=true&min_confidence=0.8`：multipart `file`；返回 JSON（见 README）。
- `GET /`：上传网页。

### 5.3 CLI

```bash
cn-alpr info
cn-alpr recognize --image demo/demo_0.jpg --json --save-annotated out.jpg
cn-alpr serve --port 8000
```

## 6. 扩展点

- **替换检测器**：实现 `BaseDetector.detect` 即可；或直接把其他 YOLO ONNX 放进 `models/` 并调整 `num_classes/class_names/keypoints/output_format`。
- **替换识别器**：实现 `BaseRecognizer.recognize`；例如接入 PP-OCRv6 车牌微调模型或 HyperLPR3 作为对照/兜底。
- **多帧/视频**：当前只做单图；可在服务层加跟踪（ByteTrack/BoT-SORT）与多帧投票，把 `PlateResult` 按 track 聚合。
- **VLM 兜底**：对 `accepted=False` 或 `confidence` 处于灰区的样本，转发给 VLM/人工复核；不要在主链路全量调用 VLM。
- **更高精度**：省份专用分类头、更高分辨率识别输入（需重新训练并调参）、检测四角点模型、CCPD 全量数据 + 自采困难样本。

## 7. 性能与限制

- 演示权重在 M4 Max CPU 上单张 640×480 平均约 9 ms（P95 约 11–14 ms），仅作参考；真实模型（YOLO26s/YOLOv8s 640）会更高。
- 运行时内存主要是 ONNX Runtime 与 OpenCV；无需加载 PyTorch。
- 当前检测框裁剪对强透视/大角度旋转的鲁棒性依赖检测框质量；使用四角点模型可显著改善，但需要关键点标注数据。
- 颜色估计是启发式，不参与合法性判定。
