#!/usr/bin/env python3
"""FastALPR（YOLOv9-t 通用车牌检测 + CCT 拉丁 OCR）零样本基线。"""
from __future__ import annotations

import os

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    args = ap.parse_args()
    from fast_alpr import ALPR

    alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", detector_conf_thresh=args.conf)
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[args.split]
    images = sorted(gt.keys())
    preds = {}
    times = []
    for i, img_name in enumerate(images):
        img = cv2.imread(str(SRC / args.split / "images" / img_name))
        t0 = time.perf_counter()
        try:
            res = alpr.predict(img)
        except Exception as e:  # noqa: BLE001
            print("ERR", img_name, e, flush=True)
            res = []
        times.append((time.perf_counter() - t0) * 1000.0)
        plist = []
        for r in res:
            det = r.detection
            bb = det.bounding_box
            ocr = r.ocr
            plist.append(
                {
                    "bbox": [float(bb.x1), float(bb.y1), float(bb.x2), float(bb.y2)],
                    "score": float(det.confidence),
                    "text": str(ocr.text) if ocr is not None else "",
                    "raw_text": str(ocr.text) if ocr is not None else "",
                    "confidence": float(np.mean(ocr.confidence)) if ocr is not None and ocr.confidence else 0.0,
                    "accepted": True,
                    "region": getattr(ocr, "region", "") if ocr is not None else "",
                }
            )
        preds[img_name] = plist
        if (i + 1) % 300 == 0:
            print(f"[fastalpr] {i+1}/{len(images)}", flush=True)
    timing = {
        "n": len(times),
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"method": "FastALPR", "split": args.split, "timing_ms": timing, "images": preds}, ensure_ascii=False), encoding="utf-8")
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
