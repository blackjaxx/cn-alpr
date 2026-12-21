"""CCPD / CCPD-Green 标注解析与数据转换工具。

CCPD 文件名格式（7 段，以 '-' 分隔）：
  area-tilt-bbox-quad-number-brightness-blurriness.jpg
其中：
  bbox   = x1&y1_x2&y2
  quad   = 4 个顶点，顺序为 右下、左下、左上、右上（CCPD 官方说明：从右下角开始）
  number = 字符下标，7 位（普通）或 8 位（新能源绿牌）
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cn_alpr.image_ops import warp_plate

CCPD_PROVINCES = list("皖沪津渝冀晋蒙辽吉黑苏浙京闽赣鲁豫鄂湘粤桂琼川贵云藏陕甘青宁新警学") + ["O"]
CCPD_ALPHABETS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + ["O"]
CCPD_ADS = list("ABCDEFGHJKLMNPQRSTUVWXYZ") + list("0123456789") + ["O"]


@dataclass
class CCPDRecord:
    filename: str
    area: float
    tilt: tuple[float, float]
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    quad: list[tuple[int, int]]  # 文件原始顺序: BR, BL, TL, TR
    quad_tl_tr_br_bl: list[tuple[int, int]]
    text: str
    indices: list[int]
    brightness: float
    blurriness: float


def decode_ccpd_number(indices: list[int]) -> str:
    if len(indices) not in (7, 8):
        raise ValueError(f"CCPD 字符下标数量应为 7 或 8，实际为 {len(indices)}")
    chars = [CCPD_PROVINCES[indices[0]], CCPD_ALPHABETS[indices[1]]]
    for k in indices[2:]:
        chars.append(CCPD_ADS[k])
    text = "".join(chars)
    if "O" in text:
        raise ValueError(f"CCPD 字符下标解码出现占位符 O: {indices}")
    return text


def parse_ccpd_filename(filename: str | Path) -> CCPDRecord:
    stem = Path(filename).stem
    parts = stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"不是合法的 CCPD 文件名（需要 7 段）: {filename}")
    area_s, tilt_s, bbox_s, quad_s, number_s, brightness_s, blur_s = parts
    try:
        area = float(area_s)
        h_tilt, v_tilt = [float(v) for v in tilt_s.split("_")]
        bbox_pts = [[int(v) for v in pair.split("&")] for pair in bbox_s.split("_")]
        quad = [(int(x), int(y)) for x, y in (pair.split("&") for pair in quad_s.split("_"))]
        indices = [int(v) for v in number_s.split("_")]
        brightness = float(brightness_s)
        blurriness = float(blur_s)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"解析 CCPD 文件名失败: {filename}: {exc}") from exc
    if len(bbox_pts) != 2 or len(quad) != 4:
        raise ValueError(f"CCPD bbox/quad 点数不合法: {filename}")
    x1, y1 = bbox_pts[0]
    x2, y2 = bbox_pts[1]
    bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    quad_tl_tr_br_bl = [quad[2], quad[3], quad[0], quad[1]]
    text = decode_ccpd_number(indices)
    return CCPDRecord(
        filename=Path(filename).name,
        area=area,
        tilt=(h_tilt, v_tilt),
        bbox=bbox,
        quad=quad,
        quad_tl_tr_br_bl=quad_tl_tr_br_bl,
        text=text,
        indices=indices,
        brightness=brightness,
        blurriness=blurriness,
    )


def yolo_label_line(bbox: tuple[float, float, float, float], img_w: int, img_h: int, class_id: int = 0) -> str:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(img_w), float(x1)))
    x2 = max(0.0, min(float(img_w), float(x2)))
    y1 = max(0.0, min(float(img_h), float(y1)))
    y2 = max(0.0, min(float(img_h), float(y2)))
    w = max(1e-6, x2 - x1)
    h = max(1e-6, y2 - y1)
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {w / img_w:.6f} {h / img_h:.6f}"


def crop_plate_by_record(image: np.ndarray, record: CCPDRecord, out_size: tuple[int, int] = (160, 48)) -> np.ndarray:
    return warp_plate(image, np.asarray(record.quad_tl_tr_br_bl, dtype=np.float32), out_size=out_size)
