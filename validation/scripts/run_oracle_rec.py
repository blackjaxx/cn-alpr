#!/usr/bin/env python3
"""对任意 LPRNet-CN ONNX 做 oracle 裁剪识别评测（GT 框裁剪，不含检测误差）。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
from cn_alpr.config import RecognizerConfig  # noqa: E402
from cn_alpr.plate_rules import postprocess_plate  # noqa: E402
from cn_alpr.recognizer import OnnxLprnetRecognizer  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-conf", type=float, default=0.80)
    ap.add_argument("--tag", default="")
    ap.add_argument("--labels", default=str(WORK / "rec" / "labels.csv"), help="labels csv（path,text,split,...）")
    args = ap.parse_args()
    cfg = RecognizerConfig(model_path=str(Path(args.onnx).resolve()), meta_path=str(Path(args.meta).resolve()))
    rec = OnnxLprnetRecognizer(cfg, "/")
    labels_path = Path(args.labels).resolve()
    rows = [r for r in csv.DictReader(open(labels_path, encoding="utf-8")) if r["split"] == args.split]
    records = []
    times = []
    for i, r in enumerate(rows):
        img = cv2.imread(str(labels_path.parent / r["path"]))
        t0 = time.perf_counter()
        out = rec.recognize(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        layer = "double" if int(r["type"]) == 2 else "single"
        accepted, text, validation, reason = postprocess_plate(
            out.text, out.confidence, layer=layer, min_confidence=args.min_conf, require_valid_pattern=True
        )
        records.append(
            {
                "image": r["image"],
                "plate_idx": int(r["plate_idx"]),
                "type": int(r["type"]),
                "clean": bool(int(r["clean"])),
                "gt": r["text"],
                "raw": out.text,
                "conf": float(out.confidence),
                "accepted": bool(accepted),
                "text": text,
                "reason": reason,
            }
        )
        if (i + 1) % 1000 == 0:
            print(f"[oracle {args.split}] {i+1}/{len(rows)}", flush=True)
    timing = {"mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"tag": args.tag, "split": args.split, "min_conf": args.min_conf, "timing_ms": timing, "records": records}, ensure_ascii=False),
        encoding="utf-8",
    )
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
