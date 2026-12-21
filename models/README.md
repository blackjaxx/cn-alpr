# 模型文件说明

本目录中的权重是**合成数据演示权重**，仅用于跑通工程、冒烟测试与演示，**不是生产模型**。

| 文件 | 大小 | 说明 |
|---|---|---|
| `plate_detector.onnx` | 9.3 MB | YOLO26n 车牌检测（2 类：single/double，输入 416×416，输出 `(1, 6, 3549)`） |
| `plate_detector.pt` | 5.1 MB | 检测训练 checkpoint（仅训练/复现用，运行时不需要） |
| `plate_detector_meta.json` | — | 检测模型元数据 |
| `lprnet.onnx` | 17 MB | LPRNet-CN 识别（输入 `(1,3,32,128)`，输出 `(1,32,73)`） |
| `lprnet.pt` | 17 MB | 识别训练 checkpoint（仅训练/复现用，运行时不需要） |
| `lprnet_meta.json` | — | 字符集（73 类，含 blank）、输入尺寸、验证准确率 |

SHA-256：

```
7f1d73fbaf587fb4442d74420b8e84d83027b1a110d8326d43f4d0c09423336f  plate_detector.onnx
a03c12f22b4fa967eb58d8d53b1149684e929bde2c58b785cf4b94f70f55d8a4  lprnet.onnx
```

训练来源：

- 数据：`python -m training.synthesize --out data/synthetic --scenes-train 800 --scenes-val 80 --rec-train 4000 --rec-val 400 --seed 42`（合成中国车牌场景与识别裁剪）
- 检测：`yolo26n.pt`，`imgsz=416`，20 epochs，MPS
- 识别：LPRNet-CN，`32×128`，55 epochs，AdamW + CosineAnnealingLR
- 端到端合成验证集（80 图 / 84 牌）：检出 84/84，整牌准确 68/84 = 80.95%，整图全对 64/80 = 80.0%；错误主要是省份简称混淆

生产使用请在 CCPD / CCPD-Green + 自采数据上重新训练（见 `docs/TRAINING.md`），替换本目录的 `*.onnx` 与 `*_meta.json` 即可，无需改代码。
