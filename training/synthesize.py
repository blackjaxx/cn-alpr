"""合成中国车牌数据：用于冒烟测试、CI 与无 CCPD 时的端到端演示。

重要说明：
- 合成数据只用于验证工程链路与训练脚本，不代表真实场景分布；
- 生产模型应在 CCPD / 自采真实数据上训练（见 training/ccpd.py 与 docs/TRAINING.md）。
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cn_alpr.charset import ALNUM, LETTERS, PROVINCES, STANDARD_SUFFIXES, save_charset
from cn_alpr.image_ops import crop_box, splice_double_layer
from cn_alpr.plate_rules import validate_plate

_FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]

_STYLES = {
    "blue": {"size": (440, 140), "bg": (16, 68, 160), "fg": (250, 250, 250), "border": (250, 250, 250)},
    "yellow": {"size": (440, 140), "bg": (250, 196, 24), "fg": (20, 20, 20), "border": (20, 20, 20)},
    "green": {"size": (480, 140), "bg": None, "fg": (15, 15, 15), "border": (15, 15, 15)},
    "white": {"size": (440, 140), "bg": (245, 245, 245), "fg": (20, 20, 20), "border": (20, 20, 20)},
    "black": {"size": (440, 140), "bg": (25, 25, 25), "fg": (245, 245, 245), "border": (245, 245, 245)},
    "double_yellow": {"size": (440, 220), "bg": (250, 196, 24), "fg": (20, 20, 20), "border": (20, 20, 20)},
}


def find_font(explicit: str | None = None) -> str:
    candidates = [explicit, os.environ.get("CN_ALPR_FONT")] + _FONT_CANDIDATES
    for path in candidates:
        if path and Path(path).exists():
            return str(path)
    raise FileNotFoundError(
        "未找到支持中文的字体，请通过 --font 或环境变量 CN_ALPR_FONT 指定一个 .ttf/.ttc 字体。"
    )


def _draw_char_slot(
    base: Image.Image,
    ch: str,
    font: ImageFont.FreeTypeFont,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int],
) -> None:
    """把单个字符渲染成高而窄的“车牌字体”，贴到指定矩形区域。"""
    x, y, w, h = box
    canvas = Image.new("RGBA", (160, 160), (0, 0, 0, 0))
    d = ImageDraw.Draw(canvas)
    d.text((20, 10), ch, font=font, fill=fill + (255,))
    bbox = canvas.getbbox()
    if bbox is None:
        return
    glyph = canvas.crop(bbox)
    glyph = glyph.resize((max(1, w), max(1, h)), Image.Resampling.LANCZOS)
    base.paste(glyph, (x, y), glyph)


def _draw_line(
    img: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont,
    center_x: int,
    center_y: int,
    slot_w: int,
    slot_h: int,
    spacing: int,
    fill: tuple[int, int, int],
    first_slot_w: int | None = None,
) -> None:
    widths = [first_slot_w if (i == 0 and first_slot_w) else slot_w for i in range(len(text))]
    total = sum(widths) + spacing * (len(text) - 1)
    x = int(center_x - total / 2)
    y = int(center_y - slot_h / 2)
    for ch, w in zip(text, widths):
        _draw_char_slot(img, ch, font, (x, y, w, slot_h), fill)
        x += w + spacing


def render_plate(text: str, kind: str = "blue", font_path: str | None = None) -> np.ndarray:
    """渲染一张正面中国车牌，返回 RGB uint8 数组。"""
    if kind not in _STYLES:
        raise ValueError(f"未知车牌类型: {kind}")
    style = _STYLES[kind]
    w, h = style["size"]
    if kind == "green":
        top = np.array([198, 242, 205], dtype=np.float32)
        bottom = np.array([32, 168, 92], dtype=np.float32)
        grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        arr = top[None, None, :] * (1 - grad) + bottom[None, None, :] * grad
        arr = np.repeat(arr, w, axis=1)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    else:
        img = Image.new("RGB", (w, h), style["bg"])
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([2, 2, w - 3, h - 3], radius=14, outline=style["border"], width=5)
    font = ImageFont.truetype(find_font(font_path), 110)
    fg = style["fg"]
    if kind == "double_yellow":
        _draw_line(img, text[:2], font, w // 2, 55, 88, 72, 10, fg, first_slot_w=96)
        _draw_line(img, text[2:], font, w // 2, 158, 62, 72, 6, fg)
    elif len(text) == 8:
        _draw_line(img, text, font, w // 2, h // 2, 44, 80, 4, fg, first_slot_w=56)
    else:
        _draw_line(img, text, font, w // 2, h // 2, 46, 80, 5, fg, first_slot_w=60)
    # 螺丝点
    for cx, cy in ((17, 17), (w - 17, 17)):
        draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(170, 170, 170))
    return np.asarray(img, dtype=np.uint8)


def split_double_render(plate_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把 render_plate(kind='double_yellow') 的输出切成上下两行。"""
    return plate_rgb[:106].copy(), plate_rgb[110:].copy()


def splice_double_render(plate_rgb: np.ndarray, out_size: tuple[int, int] = (160, 48)) -> np.ndarray:
    """把渲染好的双层牌按 2:5 宽度拼成一行，供识别器按 7 位单行牌学习。"""
    top, bottom = split_double_render(plate_rgb)
    w, h = out_size
    top_w = int(round(w * 2 / 7))
    top_r = cv2.resize(top, (top_w, h), interpolation=cv2.INTER_AREA)
    bottom_r = cv2.resize(bottom, (w - top_w, h), interpolation=cv2.INTER_AREA)
    return np.hstack([top_r, bottom_r])


def make_plate_text(rng: random.Random, kind: str) -> str:
    province = rng.choice(PROVINCES)
    letter = rng.choice(LETTERS)
    if kind == "green":
        if rng.random() < 0.8:
            body = [rng.choice("DF")] + [rng.choice(ALNUM) for _ in range(5)]
        else:
            body = [rng.choice(ALNUM) for _ in range(5)] + [rng.choice("DF")]
        text = province + letter + "".join(body)
    else:
        body = [rng.choice(ALNUM) for _ in range(5)]
        text = province + letter + "".join(body)
        if rng.random() < 0.05:
            text = province + letter + "".join(body[:4]) + rng.choice(STANDARD_SUFFIXES)
    if not validate_plate(text).valid:  # pragma: no cover - 生成逻辑兜底
        raise RuntimeError(f"生成了非法车牌: {text}")
    return text


def _random_kind(rng: random.Random) -> str:
    kinds = ["blue", "green", "yellow", "white", "black", "double_yellow"]
    weights = [0.50, 0.22, 0.12, 0.05, 0.03, 0.08]
    return rng.choices(kinds, weights=weights, k=1)[0]


def _make_background(rng: random.Random, w: int, h: int) -> np.ndarray:
    top = np.array([rng.randint(120, 200), rng.randint(140, 210), rng.randint(160, 235)], dtype=np.float32)
    bottom = np.array([rng.randint(35, 95) for _ in range(3)], dtype=np.float32)
    grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = top[None, None, :] * (1 - grad) + bottom[None, None, :] * grad
    bg = np.repeat(bg, w, axis=1)
    # 随机色块，模拟建筑/车辆
    for _ in range(rng.randint(0, 5)):
        x1, x2 = sorted([rng.randint(0, w), rng.randint(0, w)])
        y1, y2 = sorted([rng.randint(0, h), rng.randint(0, h)])
        color = np.array([rng.randint(20, 230) for _ in range(3)], dtype=np.float32)
        alpha = rng.uniform(0.25, 0.7)
        bg[y1:y2, x1:x2] = bg[y1:y2, x1:x2] * (1 - alpha) + color * alpha
    bg += np.random.default_rng(rng.randint(0, 10**9)).normal(0, 6.0, bg.shape)
    bg = np.clip(bg, 0, 255).astype(np.uint8)
    return bg


def _draw_car(rng: random.Random, bg_rgb: np.ndarray, cx: int, cy: int, plate_w: int, plate_h: int) -> None:
    """在车牌后面画一个简化的车尾/车头，增加场景真实感。"""
    h, w = bg_rgb.shape[:2]
    car_w = int(min(w * 0.9, max(plate_w * 2.2, plate_w * rng.uniform(2.0, 2.7))))
    car_h = int(min(h * 0.8, max(plate_h * 3.2, plate_h * rng.uniform(2.8, 3.8))))
    x1 = int(np.clip(cx - car_w / 2, 0, w - 1))
    y1 = int(np.clip(cy - car_h * 0.55, 0, h - 1))
    x2 = int(np.clip(x1 + car_w, x1 + 10, w - 1))
    y2 = int(np.clip(y1 + car_h, y1 + 10, h - 1))
    pil = Image.fromarray(bg_rgb)
    d = ImageDraw.Draw(pil)
    body = tuple(rng.randint(30, 220) for _ in range(3))
    d.rounded_rectangle([x1, y1, x2, y2], radius=max(8, car_w // 16), fill=body)
    # 车窗
    d.rounded_rectangle(
        [x1 + int(car_w * 0.14), y1 + int(car_h * 0.10), x2 - int(car_w * 0.14), y1 + int(car_h * 0.42)],
        radius=max(6, car_w // 24),
        fill=(25, 30, 40),
    )
    # 尾灯
    light_y = y1 + int(car_h * 0.52)
    for lx in (x1 + int(car_w * 0.05), x2 - int(car_w * 0.14)):
        d.rounded_rectangle([lx, light_y, lx + int(car_w * 0.09), light_y + int(car_h * 0.09)], radius=4, fill=(190, 20, 20))
    # 保险杠
    d.line([(x1 + 8, y2 - int(car_h * 0.14)), (x2 - 8, y2 - int(car_h * 0.14))], fill=(30, 30, 30), width=4)
    bg_rgb[:] = np.asarray(pil, dtype=np.uint8)


def make_scene(
    rng: random.Random,
    scene_size: tuple[int, int] = (640, 480),
    max_plates: int = 2,
    font_path: str | None = None,
) -> tuple[np.ndarray, list[dict]]:
    """生成一张带 1–2 块车牌的合成场景，返回 (BGR 图, 标注列表)。"""
    w, h = scene_size
    bg = _make_background(rng, w, h)
    n_plates = 1 if (max_plates <= 1 or rng.random() < 0.85) else 2
    annotations: list[dict] = []
    for pi in range(n_plates):
        kind = _random_kind(rng)
        text = make_plate_text(rng, kind)
        plate_rgb = render_plate(text, kind, font_path=font_path)
        ph0, pw0 = plate_rgb.shape[:2]
        pw = rng.randint(96, 210)
        if n_plates == 2:
            pw = min(pw, w // 3)
        ph = max(24, int(round(pw * ph0 / pw0)))
        if n_plates == 2:
            cx = rng.randint(int(w * 0.22), int(w * 0.34)) if pi == 0 else rng.randint(int(w * 0.66), int(w * 0.78))
        else:
            cx = rng.randint(int(w * 0.28), int(w * 0.72))
        cy = rng.randint(int(h * 0.38), int(h * 0.68))
        if rng.random() < 0.65:
            _draw_car(rng, bg, cx, cy, pw, ph)
        # 对车牌做旋转 + 透视扰动
        plate_small = cv2.resize(plate_rgb, (pw, ph), interpolation=cv2.INTER_AREA)
        angle = rng.uniform(-9.0, 9.0)
        rad = np.deg2rad(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        base = np.array([[-pw / 2, -ph / 2], [pw / 2, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]], dtype=np.float32)
        rot = np.stack([base[:, 0] * cos_a - base[:, 1] * sin_a, base[:, 0] * sin_a + base[:, 1] * cos_a], axis=1)
        jitter = np.array([[rng.uniform(-0.05, 0.05) * pw, rng.uniform(-0.07, 0.07) * ph] for _ in range(4)], dtype=np.float32)
        dst = (rot + jitter + np.array([cx, cy], dtype=np.float32)).astype(np.float32)
        dst[:, 0] = dst[:, 0].clip(2, w - 3)
        dst[:, 1] = dst[:, 1].clip(2, h - 3)
        src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(plate_small, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), matrix, (w, h), flags=cv2.INTER_NEAREST)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        bg = (bg.astype(np.float32) * (1 - alpha) + warped.astype(np.float32) * alpha).astype(np.uint8)
        x1, y1 = float(dst[:, 0].min()), float(dst[:, 1].min())
        x2, y2 = float(dst[:, 0].max()), float(dst[:, 1].max())
        annotations.append(
            {
                "text": text,
                "kind": kind,
                "layer": "double" if kind == "double_yellow" else "single",
                "quad": [[float(x), float(y)] for x, y in dst],
                "bbox": [max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)],
            }
        )
    # 场景级退化
    if rng.random() < 0.5:
        alpha = rng.uniform(0.8, 1.2)
        beta = rng.uniform(-18, 18)
        bg = np.clip(bg.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
    if rng.random() < 0.2:
        bg = np.clip(bg.astype(np.float32) + np.random.default_rng(rng.randint(0, 10**9)).normal(0, 5.0, bg.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(bg, cv2.COLOR_RGB2BGR), annotations


def _photometric_bgr(img: np.ndarray, rng: random.Random, strong: bool = True) -> np.ndarray:
    alpha = rng.uniform(0.65, 1.35) if strong else rng.uniform(0.85, 1.15)
    beta = rng.uniform(-28, 28) if strong else rng.uniform(-12, 12)
    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (rng.choice([3, 5]), rng.choice([3, 5])), 0)
    if rng.random() < 0.25:
        img = np.clip(
            img.astype(np.float32)
            + np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(2, 8), img.shape),
            0,
            255,
        ).astype(np.uint8)
    return img


def augment_line_crop(line_rgb: np.ndarray, rng: random.Random, out_size: tuple[int, int] = (160, 48)) -> np.ndarray:
    """把一行车牌（或双层牌拼接后的整牌）做增强后转成 BGR 裁剪图。

    增强覆盖旋转、透视、随机外扩边、低分辨率退化与光度/噪声，尽量贴近
    “检测框裁剪后送入识别器”的真实分布。
    """
    out_w, out_h = out_size
    scale = 2
    img = cv2.resize(line_rgb, (out_w * scale, out_h * scale), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    # 随机旋转
    if rng.random() < 0.7:
        angle = rng.uniform(-8.0, 8.0)
        m = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, rng.uniform(0.92, 1.05))
        img = cv2.warpAffine(img, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # 随机外扩边（模拟检测框裁剪带背景）
    if rng.random() < 0.65:
        m = rng.uniform(0.0, 0.15)
        left, right = int(W * m * rng.uniform(0.3, 1.0)), int(W * m * rng.uniform(0.3, 1.0))
        top, bottom = int(H * m * rng.uniform(0.2, 1.0)), int(H * m * rng.uniform(0.2, 1.0))
        bgc = tuple(int(v) for v in np.array([rng.randint(0, 255) for _ in range(3)]))
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=bgc)
        H, W = img.shape[:2]
    # 随机透视
    if rng.random() < 0.75:
        j = 0.05
        src = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
        dst = src + np.array([[rng.uniform(-j, j) * W, rng.uniform(-j, j) * H] for _ in range(4)], dtype=np.float32)
        dst[:, 0] = dst[:, 0].clip(0, W - 1)
        dst[:, 1] = dst[:, 1].clip(0, H - 1)
        matrix = cv2.getPerspectiveTransform(src, dst)
        img = cv2.warpPerspective(img, matrix, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    # 低分辨率退化（模拟远距离/小目标）
    if rng.random() < 0.55:
        small_w = rng.randint(56, 120)
        small_h = max(12, int(round(out_h * small_w / out_w)))
        small = cv2.resize(img, (small_w, small_h), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    return _photometric_bgr(img, rng, strong=True)


def build_synthetic_dataset(
    out_dir: str | Path,
    scenes_train: int = 420,
    scenes_val: int = 60,
    rec_train: int = 3000,
    rec_val: int = 300,
    seed: int = 42,
    scene_size: tuple[int, int] = (640, 480),
    font_path: str | None = None,
) -> dict:
    """生成检测 + 识别合成数据集，目录结构可直接用于训练脚本。"""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    for sub in [
        "det/images/train", "det/images/val", "det/labels/train", "det/labels/val",
        "rec/images/train", "rec/images/val",
    ]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    scene_rng = random.Random(seed)
    rec_rng = random.Random(seed + 1000)
    save_charset(out / "rec" / "charset.json")
    rec_rows: list[dict] = []
    det_rows: list[dict] = []
    rec_counter = {"train": 0, "val": 0}
    target = {"train": rec_train, "val": rec_val}

    def save_rec_bgr(img_bgr: np.ndarray, text: str, split: str) -> None:
        idx = rec_counter[split]
        rel = f"images/{split}/{idx:06d}.jpg"
        cv2.imwrite(str(out / "rec" / rel), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        rec_rows.append({"path": rel, "text": text, "split": split})
        rec_counter[split] += 1

    def save_rec(line_rgb: np.ndarray, text: str, split: str) -> None:
        save_rec_bgr(augment_line_crop(line_rgb, rec_rng), text, split)

    def save_scene_crop(scene_bgr: np.ndarray, ann: dict, split: str) -> None:
        """直接从场景按检测框（含 4% 边距）裁剪识别样本，匹配推理分布。"""
        crop, _ = crop_box(scene_bgr, tuple(ann["bbox"]), margin=0.04)
        if crop is None or crop.size == 0:
            return
        if ann["layer"] == "double":
            crop = splice_double_layer(crop, (160, 48))
        else:
            crop = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_LINEAR)
        crop = _photometric_bgr(crop, rec_rng, strong=False)
        save_rec_bgr(crop, ann["text"], split)

    # 1) 场景 + 对应识别样本
    for split, n_scenes in (("train", scenes_train), ("val", scenes_val)):
        for si in range(n_scenes):
            scene, anns = make_scene(scene_rng, scene_size=scene_size, font_path=font_path)
            stem = f"{split}_{si:05d}"
            cv2.imwrite(str(out / "det" / "images" / split / f"{stem}.jpg"), scene, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            lines: list[str] = []
            h, w = scene.shape[:2]
            for ann in anns:
                cls = 1 if ann["layer"] == "double" else 0
                x1, y1, x2, y2 = ann["bbox"]
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                lines.append(
                    f"{cls} {((x1 + x2) / 2) / w:.6f} {((y1 + y2) / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                )
                det_rows.append(
                    {
                        "image": f"{stem}.jpg",
                        "split": split,
                        "class_id": cls,
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "text": ann["text"],
                        "layer": ann["layer"],
                        "kind": ann["kind"],
                    }
                )
                save_scene_crop(scene, ann, split)
            (out / "det" / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2) 补足独立识别样本（干净渲染 + 强增强）
    for split in ("train", "val"):
        guard = 0
        while rec_counter[split] < target[split] and guard < target[split] * 4 + 100:
            guard += 1
            kind = _random_kind(rec_rng)
            text = make_plate_text(rec_rng, kind)
            plate_rgb = render_plate(text, kind, font_path=font_path)
            if kind == "double_yellow":
                save_rec(splice_double_render(plate_rgb), text, split)
            else:
                save_rec(plate_rgb, text, split)

    with open(out / "det" / "annotations.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "split", "class_id", "x1", "y1", "x2", "y2", "text", "layer", "kind"],
        )
        writer.writeheader()
        writer.writerows(det_rows)

    with open(out / "rec" / "labels.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "text", "split"])
        writer.writeheader()
        writer.writerows(rec_rows)

    data_yaml = (
        f"path: {str((out / 'det').resolve())}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: single\n  1: double\n"
        "nc: 2\n"
    )
    (out / "det" / "data.yaml").write_text(data_yaml, encoding="utf-8")
    stats = {
        "scenes_train": scenes_train,
        "scenes_val": scenes_val,
        "rec_train": rec_counter["train"],
        "rec_val": rec_counter["val"],
        "seed": seed,
        "scene_size": list(scene_size),
        "note": "synthetic demo data; NOT for production accuracy claims",
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":  # pragma: no cover
    import argparse

    p = argparse.ArgumentParser(description="生成中国车牌合成数据集")
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--scenes-train", type=int, default=420)
    p.add_argument("--scenes-val", type=int, default=60)
    p.add_argument("--rec-train", type=int, default=3000)
    p.add_argument("--rec-val", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--font", default=None)
    a = p.parse_args()
    print(json.dumps(build_synthetic_dataset(a.out, a.scenes_train, a.scenes_val, a.rec_train, a.rec_val, a.seed, font_path=a.font), ensure_ascii=False, indent=2))
