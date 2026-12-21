"""CTC 解码与概率工具。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def to_probabilities(x: np.ndarray) -> np.ndarray:
    """兼容 logits / log_probs / 已归一化概率三种输出。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 3:
        x = x[0]
    row_sums = x.sum(axis=-1)
    if np.all(x >= -1e-6) and np.all(row_sums > 0.99) and np.all(row_sums < 1.01):
        return x
    return softmax(x, axis=-1)


@dataclass
class CTCDecodeResult:
    text: str
    confidence: float
    char_probs: list[float]
    indices: list[int]


def greedy_decode(
    probs: np.ndarray,
    charset: list[str],
    blank_index: int = 0,
) -> CTCDecodeResult:
    """CTC 贪心解码：按时间步取 argmax，合并连续重复，再去掉 blank。

    probs 形状应为 (T, C) 或 (C, T)（自动识别）；返回每个字符对应时间步的
    最大概率均值作为置信度，便于做拒识阈值。
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim == 3:
        probs = probs[0]
    if probs.ndim != 2:
        raise ValueError(f"probs 需要是二维数组，实际形状: {probs.shape}")
    # 约定最后一维是类别维；只有最后一维不匹配而第一维匹配时才转置
    if probs.shape[1] != len(charset) and probs.shape[0] == len(charset):
        probs = probs.T
    if probs.shape[1] != len(charset):
        raise ValueError(f"probs 类别维 {probs.shape[1]} 与字符集大小 {len(charset)} 不一致")

    idx = probs.argmax(axis=1)
    maxp = probs.max(axis=1)
    chars: list[str] = []
    char_probs: list[float] = []
    indices: list[int] = []
    prev = -1
    for t, k in enumerate(idx):
        k = int(k)
        if k != prev and k != blank_index:
            chars.append(charset[k])
            char_probs.append(float(maxp[t]))
            indices.append(k)
        prev = k
    confidence = float(np.mean(char_probs)) if char_probs else 0.0
    return CTCDecodeResult(
        text="".join(chars),
        confidence=confidence,
        char_probs=char_probs,
        indices=indices,
    )
