"""车牌检测器：ONNX Runtime 上的 YOLO 系列推理与后处理。

支持三种输出布局：
- YOLOv8 / YOLO11 / YOLO26 detect： (1, 4+nc, N) 或 (1, N, 4+nc)
- YOLO pose（4 关键点）：          (1, 4+nc+8, N)
- 端到端 NMS-free 输出：           (1, N, 6) = [x1, y1, x2, y2, score, cls]

注意：本工程不包含车辆检测阶段，直接在全图上检测车牌。
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

from .config import DetectorConfig
from .image_ops import letterbox, nms, scale_boxes, xywh2xyxy
from .types import Detection

logger = logging.getLogger(__name__)

_PROVIDER_MAP = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "directml": "DmlExecutionProvider",
}


def resolve_providers(names: list[str] | None) -> list[str]:
    available = set(ort.get_available_providers())
    out: list[str] = []
    for name in names or ["cpu"]:
        provider = _PROVIDER_MAP.get(str(name).lower(), str(name))
        if provider in available and provider not in out:
            out.append(provider)
        elif provider not in available:
            logger.warning("ONNX Runtime provider 不可用: %s", provider)
    if "CPUExecutionProvider" not in out:
        out.append("CPUExecutionProvider")
    return out


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        raise NotImplementedError


class OnnxYoloDetector(BaseDetector):
    def __init__(self, cfg: DetectorConfig, project_root: str | Path):
        self.cfg = cfg
        self.model_path = Path(project_root) / cfg.model_path
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"检测模型不存在: {self.model_path}。请先运行训练/导出脚本，"
                "或在 configs/default.yaml 中修改 detector.model_path。"
            )
        self.providers = resolve_providers(cfg.providers)
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = int(shape[2]) if len(shape) == 4 and isinstance(shape[2], int) else int(cfg.input_size)
        self.input_w = int(shape[3]) if len(shape) == 4 and isinstance(shape[3], int) else int(cfg.input_size)
        if self.input_h % 32 != 0 or self.input_w % 32 != 0:
            raise ValueError(f"检测模型输入尺寸需为 32 的倍数，当前为 {self.input_h}x{self.input_w}")

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        orig_h, orig_w = image_bgr.shape[:2]
        img, ratio, pad = letterbox(image_bgr, (self.input_h, self.input_w), stride=32)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        outputs = self.session.run(None, {self.input_name: np.ascontiguousarray(tensor)})
        raw = outputs[0]
        if isinstance(raw, (list, tuple)):
            raw = raw[0]
        dets = self._parse_output(np.asarray(raw), ratio, pad, (orig_h, orig_w))
        return dets

    # ------------------------------------------------------------------
    # 输出解析
    # ------------------------------------------------------------------
    def _parse_output(
        self,
        raw: np.ndarray,
        ratio: float,
        pad: tuple[float, float],
        orig_shape: tuple[int, int],
    ) -> list[Detection]:
        arr = np.asarray(raw)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"不支持的检测输出形状: {raw.shape}")
        nc = int(self.cfg.num_classes)
        kpt = int(self.cfg.keypoints)
        v8_channels = 4 + nc + 2 * kpt
        fmt = self.cfg.output_format

        if fmt == "auto":
            # 先识别 (N, 6) 的端到端输出：最后一列是整数类别 id；
            # 当 nc=2 时 v8 输出也是 6 列，因此用“最后一列是否为整数类别”区分。
            def _looks_end2end(a: np.ndarray) -> bool:
                if a.ndim != 2 or a.shape[1] != 6 or a.shape[0] == 0 or a.shape[0] > 2000:
                    return False
                cls_col = a[:, 5]
                return bool(
                    np.allclose(cls_col, np.round(cls_col))
                    and cls_col.min() >= 0
                    and cls_col.max() < max(nc, 1)
                )

            if _looks_end2end(arr):
                fmt = "end2end"
            elif _looks_end2end(arr.T) and arr.shape[0] == 6 and arr.shape[1] <= 2000:
                arr = arr.T
                fmt = "end2end"
            else:
                fmt = "v8"

        if fmt == "end2end":
            if arr.shape[1] != 6 and arr.shape[0] == 6:
                arr = arr.T
            if arr.shape[1] != 6:
                raise ValueError(f"end2end 输出最后一维应为 6，实际形状: {arr.shape}")
            boxes = arr[:, :4].astype(np.float64)
            scores = arr[:, 4].astype(np.float64)
            class_ids = arr[:, 5].astype(np.int64)
            keypoints = None
        else:
            if arr.shape[0] == v8_channels and arr.shape[1] != v8_channels:
                arr = arr.T
            if arr.shape[1] != v8_channels:
                raise ValueError(
                    f"检测输出通道数 {arr.shape[1]} 与 4+num_classes+2*keypoints={v8_channels} 不一致；"
                    "请检查 config 中的 num_classes / keypoints。"
                )
            boxes_xywh = arr[:, :4].astype(np.float64)
            cls_scores = arr[:, 4 : 4 + nc].astype(np.float64)
            # 兼容直接导出 logits 的模型
            if cls_scores.size and (cls_scores.max() > 1.5 or cls_scores.min() < -0.5):
                cls_scores = 1.0 / (1.0 + np.exp(-cls_scores))
            class_ids = cls_scores.argmax(axis=1).astype(np.int64)
            scores = cls_scores.max(axis=1)
            boxes = xywh2xyxy(boxes_xywh)
            keypoints = None
            if kpt > 0:
                kp = arr[:, 4 + nc : 4 + nc + 2 * kpt].astype(np.float64).reshape(-1, kpt, 2)
                kp[..., 0] = (kp[..., 0] - pad[0]) / max(ratio, 1e-9)
                kp[..., 1] = (kp[..., 1] - pad[1]) / max(ratio, 1e-9)
                kp[..., 0] = kp[..., 0].clip(0, orig_shape[1] - 1)
                kp[..., 1] = kp[..., 1].clip(0, orig_shape[0] - 1)
                keypoints = kp

        boxes = scale_boxes(boxes, ratio, pad, orig_shape)
        valid = (
            (scores >= float(self.cfg.conf_threshold))
            & (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )
        boxes, scores, class_ids = boxes[valid], scores[valid], class_ids[valid]
        if keypoints is not None:
            keypoints = keypoints[valid]
        if boxes.size == 0:
            return []

        keep = nms(boxes, scores, float(self.cfg.iou_threshold))
        keep = keep[: max(1, int(self.cfg.max_detections))]
        results: list[Detection] = []
        for idx in keep:
            kps = None
            if keypoints is not None:
                kps = [(float(x), float(y)) for x, y in keypoints[idx]]
            results.append(
                Detection(
                    box=tuple(float(v) for v in boxes[idx]),  # type: ignore[arg-type]
                    score=float(scores[idx]),
                    class_id=int(class_ids[idx]),
                    keypoints=kps,
                )
            )
        return results
