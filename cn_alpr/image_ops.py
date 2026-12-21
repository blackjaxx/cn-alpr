"""图像处理工具：letterbox、NMS、透视矫正、颜色估计、双层牌切分。"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def letterbox(
    image: np.ndarray,
    new_shape: tuple[int, int] | int = (416, 416),
    color: tuple[int, int, int] = (114, 114, 114),
    stride: int = 32,
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """保持宽高比缩放并居中填充，返回 (图像, 缩放比, (pad_x, pad_y))。"""
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    h, w = image.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw = (new_shape[1] - new_w) / 2.0
    dh = (new_shape[0] - new_h) / 2.0
    if (w, h) != (new_w, new_h):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    # 如果 new_shape 不是 stride 的整数倍，补到 stride 的整数倍
    if stride > 1:
        pad_h = (stride - (top + new_h + bottom) % stride) % stride
        pad_w = (stride - (left + new_w + right) % stride) % stride
        bottom += pad_h
        right += pad_w
    image = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return image, float(r), (float(left), float(top))


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64)
    out = boxes.copy()
    out[..., 0] = boxes[..., 0] - boxes[..., 2] / 2.0
    out[..., 1] = boxes[..., 1] - boxes[..., 3] / 2.0
    out[..., 2] = boxes[..., 0] + boxes[..., 2] / 2.0
    out[..., 3] = boxes[..., 1] + boxes[..., 3] / 2.0
    return out


def xyxy2xywh(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64)
    out = boxes.copy()
    out[..., 0] = (boxes[..., 0] + boxes[..., 2]) / 2.0
    out[..., 1] = (boxes[..., 1] + boxes[..., 3]) / 2.0
    out[..., 2] = boxes[..., 2] - boxes[..., 0]
    out[..., 3] = boxes[..., 3] - boxes[..., 1]
    return out


def scale_boxes(
    boxes: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    orig_shape: tuple[int, int],
) -> np.ndarray:
    """把 letterbox 输入坐标系下的 xyxy 框映射回原图坐标并裁剪。"""
    boxes = np.asarray(boxes, dtype=np.float64).copy()
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    pad_x, pad_y = pad
    h, w = orig_shape[:2]
    boxes[..., [0, 2]] = (boxes[..., [0, 2]] - pad_x) / max(ratio, 1e-9)
    boxes[..., [1, 3]] = (boxes[..., [1, 3]] - pad_y) / max(ratio, 1e-9)
    boxes[..., [0, 2]] = boxes[..., [0, 2]].clip(0, w)
    boxes[..., [1, 3]] = boxes[..., [1, 3]].clip(0, h)
    return boxes


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    area2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area1 + area2 - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.45) -> list[int]:
    """标准非极大值抑制，返回保留下标（按分数降序）。"""
    boxes = np.asarray(boxes, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if boxes.size == 0:
        return []
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        ious = box_iou(boxes[i], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return keep


def order_quad_points(pts: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """把 4 个角点排成 左上、右上、右下、左下。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_plate(
    image: np.ndarray,
    quad: np.ndarray | Sequence[Sequence[float]],
    out_size: tuple[int, int] = (160, 48),
) -> np.ndarray:
    """按四角点做透视矫正，输出固定尺寸车牌图（BGR）。"""
    src = order_quad_points(quad)
    w, h = out_size
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


def crop_box(
    image: np.ndarray,
    box: tuple[float, float, float, float],
    margin: float = 0.04,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """按框裁剪并向外扩 margin（相对宽高），返回 (裁剪图, 实际框)。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    x1 = max(0, int(round(x1 - bw * margin)))
    y1 = max(0, int(round(y1 - bh * margin)))
    x2 = min(w, int(round(x2 + bw * margin)))
    y2 = min(h, int(round(y2 + bh * margin)))
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0, 3), dtype=np.uint8), (x1, y1, x2, y2)
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def estimate_plate_color(crop_bgr: np.ndarray) -> tuple[str, float]:
    """基于 HSV 像素占比的启发式车牌底色估计。

    仅作为辅助信息与后处理提示，不参与字符识别；对极端光照/褪色车牌可能失效。
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return "unknown", 0.0
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    total = float(h.size)
    masks = {
        "blue": (h >= 95) & (h <= 130) & (s >= 80) & (v >= 50),
        "yellow": (h >= 15) & (h <= 40) & (s >= 80) & (v >= 80),
        "green": (h >= 40) & (h <= 90) & (s >= 60) & (v >= 50),
        "white": (s <= 45) & (v >= 170),
        "black": v <= 70,
    }
    ratios = {name: float(mask.sum()) / total for name, mask in masks.items()}
    label = max(ratios, key=ratios.get)
    conf = ratios[label]
    if conf < 0.22:
        return "unknown", conf
    return label, conf


def split_double_layer(crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把双层车牌裁剪切成上下两行。

    在高度 30%–70% 区间内寻找行灰度标准差最小的位置（通常是两行之间的
    纯色间隙）；找不到时回退到 48% 处切分。
    """
    h, w = crop_bgr.shape[:2]
    if h < 8:
        mid = max(1, h // 2)
        return crop_bgr[:mid], crop_bgr[mid:]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_std = gray.std(axis=1)
    lo, hi = max(1, int(0.30 * h)), min(h - 1, int(0.70 * h))
    if hi > lo:
        split = lo + int(np.argmin(row_std[lo:hi]))
    else:
        split = int(0.48 * h)
    split = int(np.clip(split, max(1, int(0.25 * h)), min(h - 1, int(0.75 * h))))
    return crop_bgr[:split].copy(), crop_bgr[split:].copy()


def splice_double_layer(
    crop_bgr: np.ndarray,
    out_size: tuple[int, int] = (160, 48),
    top_ratio: float = 2.0 / 7.0,
) -> np.ndarray:
    """把双层车牌“拼”成一行：上行 2 字 + 下行 5 字，按 2:5 宽度拼接。

    这样识别器可以像读普通 7 位单行车牌一样利用完整序列上下文，
    避免“只给 2 个字让模型猜省份”的歧义。
    """
    top, bottom = split_double_layer(crop_bgr)
    w, h = out_size
    top_w = max(8, min(w - 8, int(round(w * top_ratio))))
    top_r = cv2.resize(top, (top_w, h), interpolation=cv2.INTER_LINEAR)
    bottom_r = cv2.resize(bottom, (w - top_w, h), interpolation=cv2.INTER_LINEAR)
    return np.hstack([top_r, bottom_r])
