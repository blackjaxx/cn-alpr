#!/usr/bin/env python3
"""HyperLPR3 端到端基线：在 CRPD_double 测试/验证集上推理并保存统一格式预测。"""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--work-dir", default=None, help="work 目录（默认 work/crpd_double）")
    ap.add_argument("--src-dir", default=None, help="原始数据目录（默认 CRPD_double）")
    args = ap.parse_args()
    global WORK, SRC
    if args.work_dir:
        WORK = Path(args.work_dir)
    if args.src_dir:
        SRC = Path(args.src_dir)
    import hyperlpr3 as lpr3

    catcher = lpr3.LicensePlateCatcher(detect_level=lpr3.DETECT_LEVEL_LOW)
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[args.split]
    images = sorted(gt.keys())
    preds = {}
    times = []
    for i, img_name in enumerate(images):
        img = cv2.imread(str(SRC / args.split / "images" / img_name))
        t0 = time.perf_counter()
        try:
            res = catcher(img)
        except Exception as e:  # noqa: BLE001
            print("ERR", img_name, e, flush=True)
            res = []
        times.append((time.perf_counter() - t0) * 1000.0)
        plist = []
        for r in res:
            text, conf, _typ, box = r[0], float(r[1]), r[2], r[3]
            plist.append(
                {
                    "bbox": [float(v) for v in box],
                    "score": float(conf),
                    "text": str(text),
                    "raw_text": str(text),
                    "confidence": float(conf),
                    "accepted": True,
                }
            )
        preds[img_name] = plist
        if (i + 1) % 300 == 0:
            print(f"[hyperlpr] {i+1}/{len(images)}", flush=True)
    timing = {
        "n": len(times),
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"method": "HyperLPR3", "split": args.split, "timing_ms": timing, "images": preds}, ensure_ascii=False), encoding="utf-8")
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
