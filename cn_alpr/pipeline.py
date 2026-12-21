"""端到端流水线：全图车牌检测 → 透视/裁剪 → 字符识别 → 规则后处理。"""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from .config import AppConfig
from .detector import BaseDetector, OnnxYoloDetector
from .image_ops import (
    crop_box,
    estimate_plate_color,
    order_quad_points,
    splice_double_layer,
    warp_plate,
)
from .plate_rules import postprocess_plate
from .recognizer import BaseRecognizer, OnnxLprnetRecognizer
from .types import Detection, PlateResult, Recognition


class PlatePipeline:
    def __init__(
        self,
        detector: BaseDetector,
        recognizer: BaseRecognizer,
        cfg: AppConfig,
    ):
        self.detector = detector
        self.recognizer = recognizer
        self.cfg = cfg
        self.class_names = list(cfg.detector.class_names)

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "PlatePipeline":
        detector = OnnxYoloDetector(cfg.detector, cfg.project_root)
        recognizer = OnnxLprnetRecognizer(cfg.recognizer, cfg.project_root)
        return cls(detector, recognizer, cfg)

    # ------------------------------------------------------------------
    def recognize(
        self,
        image_bgr: np.ndarray,
        min_confidence: float | None = None,
    ) -> list[PlateResult]:
        if image_bgr is None or image_bgr.size == 0:
            return []
        detections = self.detector.detect(image_bgr)
        results: list[PlateResult] = []
        for det in detections:
            result = self._process_detection(image_bgr, det, min_confidence)
            if result is not None:
                results.append(result)
        results.sort(key=lambda r: (-r.accepted, -r.detector_score))
        return results

    # ------------------------------------------------------------------
    def _layer_for(self, det: Detection) -> str:
        name = ""
        if 0 <= det.class_id < len(self.class_names):
            name = str(self.class_names[det.class_id]).lower()
        if name in {"double", "double_layer", "two_line", "双层"}:
            return "double"
        if len(self.class_names) == 1:
            # 单类检测器：用宽高比兜底判断双层牌
            if det.aspect_ratio < float(self.cfg.detector.double_layer_aspect):
                return "double"
        return "single"

    def _crop_for(self, image: np.ndarray, det: Detection, layer: str) -> tuple[np.ndarray, list[list[float]] | None]:
        quad_out: list[list[float]] | None = None
        if det.keypoints is not None and len(det.keypoints) == 4:
            quad = order_quad_points(np.asarray(det.keypoints, dtype=np.float32))
            quad_out = [[float(x), float(y)] for x, y in quad]
            out_h = 96 if layer == "double" else 48
            crop = warp_plate(image, quad, (160, out_h))
            return crop, quad_out
        crop, _ = crop_box(image, det.box, margin=float(self.cfg.rules.crop_margin))
        x1, y1, x2, y2 = det.box
        quad_out = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        return crop, quad_out

    def _recognize_crop(self, crop: np.ndarray, layer: str) -> Recognition:
        if layer == "double" and self.cfg.recognizer.double_layer_split:
            # 双层牌先按 2:5 宽度拼成一行，再按普通 7 位牌识别，避免省份歧义
            spliced = splice_double_layer(crop, (self.cfg.recognizer.img_width, self.cfg.recognizer.img_height))
            return self.recognizer.recognize(spliced)
        return self.recognizer.recognize(crop)

    def _process_detection(
        self,
        image: np.ndarray,
        det: Detection,
        min_confidence: float | None,
    ) -> PlateResult | None:
        layer = self._layer_for(det)
        crop, quad = self._crop_for(image, det, layer)
        if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None
        color, color_conf = estimate_plate_color(crop)
        rec = self._recognize_crop(crop, layer)
        rules = self.cfg.rules
        if min_confidence is not None:
            rules = replace(rules, min_confidence=float(min_confidence))
        accepted, text, validation, reason = postprocess_plate(
            rec.text,
            rec.confidence,
            layer=layer,
            min_confidence=rules.min_confidence,
            require_valid_pattern=rules.require_valid_pattern,
            accept_green=rules.accept_green,
            accept_special=rules.accept_special,
        )
        return PlateResult(
            box=tuple(float(v) for v in det.box),  # type: ignore[arg-type]
            quad=quad,
            text=text,
            raw_text=rec.raw_text,
            confidence=float(rec.confidence),
            color=color,
            color_confidence=float(color_conf),
            plate_kind=validation.kind,
            layer=layer,
            accepted=bool(accepted),
            reason=reason,
            detector_score=float(det.score),
            class_id=int(det.class_id),
        )


def timed_recognize(
    pipeline: PlatePipeline,
    image_bgr: np.ndarray,
    min_confidence: float | None = None,
) -> tuple[list[PlateResult], float]:
    """返回 (结果, 耗时毫秒)，用于 CLI/服务与基准测试。"""
    t0 = time.perf_counter()
    results = pipeline.recognize(image_bgr, min_confidence=min_confidence)
    return results, (time.perf_counter() - t0) * 1000.0
