#!/usr/bin/env python3
"""传统图像处理基线：HSV 颜色分割 + 形态学 + 轮廓几何筛选的车牌检测器。

不做任何学习；参数在 val 上粗调后固定，用于与深度学习方法对比。
"""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))


def nms(boxes: np.ndarray, scores: np.ndarray, thr: float = 0.35) -> list[int]:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        b = boxes[i]
        rest = boxes[order[1:]]
        xx1 = np.maximum(b[0], rest[:, 0]); yy1 = np.maximum(b[1], rest[:, 1])
        xx2 = np.minimum(b[2], rest[:, 2]); yy2 = np.minimum(b[3], rest[:, 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        a1 = (b[2] - b[0]) * (b[3] - b[1])
        a2 = (rest[:, 2] - rest[:, 0]) * (rest[:, 3] - rest[:, 1])
        iou = inter / np.maximum(a1 + a2 - inter, 1e-9)
        order = order[1:][iou <= thr]
    return keep


def detect_classical(image: np.ndarray, params: dict | None = None) -> list[tuple[list[float], float]]:
    p = {
        "target_w": 960,
        "min_h": 12,
        "max_h": 110,
        "min_aspect": 1.7,
        "max_aspect": 5.0,
        "min_rect": 0.45,
        "min_color": 0.45,
    }
    if params:
        p.update(params)
    h0, w0 = image.shape[:2]
    scale = p["target_w"] / float(w0)
    img = cv2.resize(image, (p["target_w"], int(round(h0 * scale))), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m_blue = (H >= 95) & (H <= 130) & (S >= 70) & (V >= 40)
    m_yellow = (H >= 15) & (H <= 40) & (S >= 70) & (V >= 70)
    m_green = (H >= 40) & (H <= 90) & (S >= 50) & (V >= 45)
    mask = ((m_blue | m_yellow | m_green).astype(np.uint8)) * 255
    k1 = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
    k2 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes, scores = [], []
    for c in contours:
        rect = cv2.minAreaRect(c)
        (cx, cy), (rw, rh), angle = rect
        if rw < rh:
            rw, rh = rh, rw
        if rh < p["min_h"] or rh > p["max_h"]:
            continue
        aspect = rw / max(rh, 1e-6)
        if aspect < p["min_aspect"] or aspect > p["max_aspect"]:
            continue
        area_rect = rw * rh
        if area_rect <= 0:
            continue
        rect_ratio = cv2.contourArea(c) / area_rect
        if rect_ratio < p["min_rect"]:
            continue
        pts = cv2.boxPoints(rect).astype(np.float32)
        x1, y1 = pts[:, 0].min(), pts[:, 1].min()
        x2, y2 = pts[:, 0].max(), pts[:, 1].max()
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)
        if x2 - x1 < 10 or y2 - y1 < 5:
            continue
        # 颜色占比
        roi = mask[int(y1):int(y2), int(x1):int(x2)]
        color_frac = float((roi > 0).mean()) if roi.size else 0.0
        if color_frac < p["min_color"]:
            continue
        # 评分：颜色占比 × 矩形度 × 宽高比先验（2.8 最佳）
        aspect_prior = float(np.exp(-0.5 * ((aspect - 2.8) / 0.7) ** 2))
        score = float(min(1.0, color_frac) * min(1.0, rect_ratio) * (0.5 + 0.5 * aspect_prior))
        boxes.append([x1 / scale, y1 / scale, x2 / scale, y2 / scale])
        scores.append(score)
    if not boxes:
        return []
    boxes_a = np.array(boxes, dtype=np.float64)
    scores_a = np.array(scores, dtype=np.float64)
    keep = nms(boxes_a, scores_a, 0.35)
    return [(boxes_a[i].tolist(), float(scores_a[i])) for i in keep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[args.split]
    images = sorted(gt.keys())
    if args.limit:
        images = images[: args.limit]
    preds = {}
    times = []
    for i, img_name in enumerate(images):
        img = cv2.imread(str(SRC / args.split / "images" / img_name))
        t0 = time.perf_counter()
        res = detect_classical(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds[img_name] = [{"bbox": b, "score": s} for b, s in res]
        if (i + 1) % 300 == 0:
            print(f"[classical] {i+1}/{len(images)}", flush=True)
    timing = {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"method": "ClassicalCV", "split": args.split, "timing_ms": timing, "images": preds}, ensure_ascii=False), encoding="utf-8")
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
