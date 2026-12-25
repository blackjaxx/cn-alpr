#!/usr/bin/env python3
"""仅运行检测器（ONNX）并保存统一格式预测，用于检测指标评测。"""
from __future__ import annotations

import os

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
from cn_alpr.config import DetectorConfig  # noqa: E402
from cn_alpr.detector import OnnxYoloDetector  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--input-size", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--class-names", default="single,double")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--work-dir", default=None, help="work 目录（默认 work/crpd_double）")
    ap.add_argument("--src-dir", default=None, help="原始数据目录（默认 CRPD_double）")
    args = ap.parse_args()
    global WORK, SRC
    if args.work_dir:
        WORK = Path(args.work_dir)
    if args.src_dir:
        SRC = Path(args.src_dir)
    cfg = DetectorConfig(
        model_path=str(Path(args.onnx).resolve()),
        input_size=args.input_size,
        conf_threshold=args.conf,
        iou_threshold=0.45,
        num_classes=args.num_classes,
        class_names=args.class_names.split(","),
        output_format="auto",
        keypoints=0,
        providers=["cpu"],
        max_detections=20,
    )
    det = OnnxYoloDetector(cfg, "/")
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[args.split]
    images = sorted(gt.keys())
    if args.limit:
        images = images[: args.limit]
    preds = {}
    times = []
    for i, name in enumerate(images):
        img = cv2.imread(str(SRC / args.split / "images" / name))
        t0 = time.perf_counter()
        dets = det.detect(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        preds[name] = [{"bbox": [float(v) for v in d.box], "score": float(d.score), "class_id": int(d.class_id)} for d in dets]
        if (i + 1) % 300 == 0:
            print(f"[det {args.split}] {i+1}/{len(images)}", flush=True)
    timing = {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"tag": args.tag, "split": args.split, "timing_ms": timing, "images": preds}, ensure_ascii=False), encoding="utf-8")
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
