"""可视化：在图上绘制检测框、车牌文本与状态（支持中文）。"""
from __future__ import annotations

import base64
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .types import PlateResult

_FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def find_cjk_font() -> str | None:
    env = os.environ.get("CN_ALPR_FONT")
    candidates = ([env] if env else []) + _FONT_CANDIDATES
    for path in candidates:
        if path and Path(path).exists():
            return path
    return None


def _get_font(size: int = 20) -> ImageFont.ImageFont:
    path = find_cjk_font()
    if path:
        try:
            return ImageFont.truetype(path, size)
        except Exception:  # pragma: no cover
            pass
    return ImageFont.load_default()


def draw_results(
    image_bgr: np.ndarray,
    results: list[PlateResult],
    font_path: str | None = None,
) -> np.ndarray:
    """返回带标注的 BGR 图像（不修改原图）。"""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _get_font(20) if not font_path else ImageFont.truetype(font_path, 20)
    small = _get_font(16) if not font_path else ImageFont.truetype(font_path, 16)

    for r in results:
        x1, y1, x2, y2 = [int(round(v)) for v in r.box]
        color = (0, 190, 0) if r.accepted else (220, 40, 40)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        if r.quad:
            pts = [(int(round(x)), int(round(y))) for x, y in r.quad]
            if len(pts) == 4:
                draw.line(pts + [pts[0]], fill=(255, 170, 0), width=2)
        status = r.text if r.accepted else (r.text or "--")
        label = f"{status} {r.confidence:.2f} {r.color}/{r.layer}"
        if not r.accepted:
            label += f" [{r.reason}]"
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ty = y1 - th - 8
        if ty < 0:
            ty = y1 + 4
        tx = max(0, min(x1, pil.width - tw - 8))
        draw.rectangle([tx, ty, tx + tw + 8, ty + th + 6], fill=color)
        draw.text((tx + 4, ty + 2), label, font=font, fill=(255, 255, 255))
        if r.accepted and r.plate_kind in ("new_energy", "special", "embassy"):
            sub = f"{r.plate_kind} {r.color_confidence:.2f}"
            draw.text((x1, min(pil.height - 18, y2 + 4)), sub, font=small, fill=color)

    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def encode_image_base64(image_bgr: np.ndarray, ext: str = ".jpg", quality: int = 90) -> str:
    if ext.lower() in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(ext, image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    else:
        ok, buf = cv2.imencode(ext, image_bgr)
    if not ok:
        raise ValueError("图像编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def decode_image_base64(data: str) -> np.ndarray:
    if "," in data and data.strip().startswith("data:"):
        data = data.split(",", 1)[1]
    buf = np.frombuffer(base64.b64decode(data), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解码 base64 图像")
    return img
