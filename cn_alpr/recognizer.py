"""车牌字符识别器：ONNX Runtime 上的 LPRNet（CTC）。

识别器只负责“已矫正的车牌裁剪图 → 文本 + 置信度”，不包含任何检测逻辑。
"""
from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .charset import CHARSET, BLANK_INDEX
from .config import RecognizerConfig
from .ctc import greedy_decode, to_probabilities
from .detector import resolve_providers
from .types import Recognition

logger = logging.getLogger(__name__)


class BaseRecognizer(ABC):
    @abstractmethod
    def recognize(self, crop_bgr: np.ndarray) -> Recognition:
        raise NotImplementedError


class OnnxLprnetRecognizer(BaseRecognizer):
    def __init__(self, cfg: RecognizerConfig, project_root: str | Path):
        self.cfg = cfg
        self.model_path = Path(project_root) / cfg.model_path
        self.meta_path = Path(project_root) / cfg.meta_path
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"识别模型不存在: {self.model_path}。请先运行训练/导出脚本，"
                "或在 configs/default.yaml 中修改 recognizer.model_path。"
            )
        meta: dict = {}
        if self.meta_path.exists():
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        else:
            logger.warning("识别模型元数据不存在: %s，使用默认字符集与尺寸", self.meta_path)
        self.charset: list[str] = [str(c) for c in meta.get("charset", CHARSET)]
        self.blank_index = int(meta.get("blank_index", BLANK_INDEX))
        self.img_h = int(meta.get("img_height", cfg.img_height))
        self.img_w = int(meta.get("img_width", cfg.img_width))
        self.providers = resolve_providers(cfg.providers)
        self.session = ort.InferenceSession(str(self.model_path), providers=self.providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.img_h, self.img_w = int(shape[2]), int(shape[3])
        self.output_name = self.session.get_outputs()[0].name

    def preprocess(self, crop_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5  # [-1, 1]
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def recognize(self, crop_bgr: np.ndarray) -> Recognition:
        if crop_bgr is None or crop_bgr.size == 0:
            return Recognition(text="", raw_text="", confidence=0.0)
        x = self.preprocess(crop_bgr)
        logits = np.asarray(self.session.run([self.output_name], {self.input_name: x})[0])
        probs = to_probabilities(logits)
        # 约定 (T, C)；若模型输出为 (C, T)，转置
        if probs.ndim == 2 and probs.shape[1] != len(self.charset) and probs.shape[0] == len(self.charset):
            probs = probs.T
        result = greedy_decode(probs, self.charset, self.blank_index)
        return Recognition(
            text=result.text,
            raw_text=result.text,
            confidence=float(result.confidence),
            char_probs=list(result.char_probs),
        )
