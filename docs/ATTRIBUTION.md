# 学术致谢与实现边界说明

## 1. 声明

> **本方案参考了 ECCV 2018 的论文《License Plate Detection and Recognition in Unconstrained Scenarios》（Silva & Jung），吸收了其“检测 → 矫正 → 字符识别”的核心思想；但该思路已针对中国国内车牌场景进行工程落地，适配国内车牌的整个工程（检测、矫正、识别、规则后处理、训练、部署）均为重新编写与实现，而非直接套用原论文方案。**

本仓库是独立实现。仓库中**不包含** `sergiomsilva/alpr-unconstrained` 或任何 fork 的源代码、模型权重、配置文件或训练数据；也不依赖其 Python 包、Darknet 代码或预训练权重。原仓库为 GPL-3.0 许可，本工程为独立编写的 MIT 许可代码；两者仅在“学术思想”层面存在参考关系，不构成代码衍生作品。

## 2. 参考的论文

- Sergio Montazzolli Silva, Claudio Rosito Jung. *License Plate Detection and Recognition in Unconstrained Scenarios*. ECCV 2018, pp. 580–596. DOI: [10.1007/978-3-030-01258-8_36](https://doi.org/10.1007/978-3-030-01258-8_36)

```bibtex
@INPROCEEDINGS{silva2018a,
  author={S. M. Silva and C. R. Jung},
  booktitle={2018 European Conference on Computer Vision (ECCV)},
  title={License Plate Detection and Recognition in Unconstrained Scenarios},
  year={2018},
  pages={580-596},
  doi={10.1007/978-3-030-01258-8_36},
  month={Sep},
}
```

## 3. 吸收了什么

1. **“检测 → 矫正 → 识别”的问题分解**：先把车牌区域从图中定位出来，再做几何矫正，最后做字符识别；对于倾斜、透视、小尺寸车牌，先矫正再识别能显著降低识别器负担。
2. **把车牌当作平面矩形目标**：利用车牌的矩形/平面先验做几何变换，而不是只用轴对齐框硬裁。
3. **端到端系统视角**：不仅关注单个模型，还关注检测、矫正、识别、后处理与最终整牌准确率的关系。
4. **对“无约束场景”的重视**：承认真实场景存在倾斜、模糊、光照、遮挡、尺度变化，评测必须覆盖困难样本。

## 4. 没有采用什么

| 原论文方案 | 本工程的做法 | 原因 |
|---|---|---|
| YOLOv2（Darknet）先做车辆检测 | **移除车辆检测阶段**，全图直接检测车牌 | 现代车牌检测器已足够强；车辆阶段会引入“漏车=漏牌”、摩托车缺失、小目标被裁掉等问题，并增加延迟 |
| WPOD-Net（21 层全卷积，回归仿射参数，240×80 输出） | YOLO 系列车牌检测（YOLOv8/11/26 微调）；可选 YOLO-pose 四角点 + 透视变换 | 现代检测器精度/速度/部署生态更好；四角点单应可处理透视，仿射只能处理旋转/剪切 |
| 改进 YOLO 的 OCR-Net（7 位拉丁字符，合成数据训练） | 自研 **LPRNet-CN**（CNN + CTC，73 类中文字符集） | 中国车牌含省份汉字、新能源 8 位、双层牌、特殊后缀；原 OCR 不适用 |
| 固定 7 位拉丁字符输出 | 普通 7 位 / 新能源 8 位 / 使馆牌 / 特殊后缀；双层牌 2:5 拼接 | 中国号牌结构复杂，需要字符集与规则共同约束 |
| 无规则后处理（仅阈值） | 省份白名单、长度、D/F 校验、O/0 与 I/1 纠正、置信度拒识 | 降低错牌放行；把“不确定”显式暴露给人工/VLM 复核 |
| Python 2.7 + Darknet + TensorFlow | Python 3 + ONNX Runtime + FastAPI | 运行时去框架化、易部署、易容器化 |
| 原论文权重/训练数据 | 全部重新训练：合成数据演示权重 + CCPD/自采数据训练脚本 | 领域适配（中国大陆车牌）与许可边界 |

## 5. 针对国内车牌重新实现的关键点

1. **字符集**（`cn_alpr/charset.py`）：31 个省份简称 + 24 个字母（去 I/O）+ 10 个数字 + 警/学/挂/港/澳/使/领，共 73 类（含 1 个 CTC blank）。
2. **双层牌**（`cn_alpr/image_ops.py::splice_double_layer`）：检测到双层牌后，按 2:5 宽度把上下两行拼成一行，再按普通 7 位牌识别；避免单独识别 2 字上行时省份高度歧义。
3. **号牌规则**（`cn_alpr/plate_rules.py`）：
   - 普通 7 位：省份 + 字母 + 4 位字母数字 + 字母数字/警学挂港澳；
   - 新能源 8 位：省份 + 字母 + 6 位字母数字，且必须含 D/F；
   - 使馆/领事馆：使/领 + 6 位数字；
   - 只做安全的 O→0、I→1（中国车牌不使用 I/O），不全局替换 S/B/Z 等合法字母；
   - 低置信度/结构不合法 → 拒识并给出原因。
4. **检测输出解析**（`cn_alpr/detector.py`）：同时支持 YOLOv8/11/26 detect 的 `(1, 4+nc, N)`、端到端 `(1, N, 6)`、YOLO-pose 的 `(1, 4+nc+2k, N)` 四角点输出；全图 letterbox、NMS、坐标映射。
5. **训练数据**（`training/ccpd.py`、`training/synthesize.py`）：
   - CCPD 文件名解析：`area-tilt-bbox-quad-number-brightness-blurriness.jpg`；四角点顺序为右下、左下、左上、右上；支持 7 位与 8 位下标解码；
   - 合成数据：蓝色/黄色/绿色新能源/白色/黑色/双层黄牌，随机省份/字母/数字、透视/旋转/模糊/低分辨率/噪声，用于演示与 CI。
6. **部署**（`cn_alpr/service.py`、`cn_alpr/cli.py`、`Dockerfile`）：ONNX Runtime 推理、FastAPI 上传接口、内置网页、命令行、Docker。

## 6. 许可与合规边界

- 本工程代码：MIT（见根目录 `LICENSE`）。
- 原论文仓库 `sergiomsilva/alpr-unconstrained`：GPL-3.0；本工程未复制其代码或权重，不适用其 GPL 条款。
- 训练/导出脚本使用 Ultralytics YOLO（AGPL-3.0 或商业许可）；使用 Ultralytics 训练/导出的模型可能受 AGPL-3.0 约束。闭源商用前请咨询法务，或替换为许可兼容的检测器实现（如 YOLOX、RT-DETR、PaddleDetection 等）。
- 车牌图片与车辆轨迹属于个人信息，请遵守《中华人民共和国个人信息保护法》等法规，做好采集告知、最小化存储、访问控制与脱敏。

## 7. 学术引用建议

如果本工程或其中的方法对你的研究有帮助，请引用原论文（上述 BibTeX），并在文中说明本工程是针对中国车牌场景的独立重新实现，而非原论文官方代码。
