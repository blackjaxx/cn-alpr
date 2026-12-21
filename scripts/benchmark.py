#!/usr/bin/env python3
"""对一组图片做端到端延迟基准测试。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cn_alpr.config import load_config  # noqa: E402
from cn_alpr.pipeline import PlatePipeline  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CN-ALPR 延迟基准")
    p.add_argument("--images", required=True, help="图片目录")
    p.add_argument("--config", default=None)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--runs", type=int, default=20, help="总运行次数（循环读取图片）")
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    pipeline = PlatePipeline.from_config(cfg)
    files = sorted(p for p in Path(args.images).rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        print("未找到图片", file=sys.stderr)
        return 2
    images = []
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            images.append(img)
    if not images:
        print("图片均无法读取", file=sys.stderr)
        return 2
    for i in range(args.warmup):
        pipeline.recognize(images[i % len(images)])
    times: list[float] = []
    counts: list[int] = []
    for i in range(args.runs):
        img = images[i % len(images)]
        t0 = time.perf_counter()
        res = pipeline.recognize(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        counts.append(len(res))
    arr = np.asarray(times, dtype=np.float64)
    summary = {
        "images": len(images),
        "runs": args.runs,
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
        "avg_plates": round(float(np.mean(counts)), 2),
        "providers": {"detector": cfg.detector.providers, "recognizer": cfg.recognizer.providers},
        "input_size": cfg.detector.input_size,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
