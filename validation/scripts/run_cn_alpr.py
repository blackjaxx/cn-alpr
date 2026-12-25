#!/usr/bin/env python3
"""在 CRPD_double 上运行 cn-alpr 流水线（端到端 + oracle 识别），保存统一格式预测。

用法：
  python run_cn_alpr.py --config configs/default.yaml --split test --conf 0.05 \
      --out-preds results/demo_test_preds.json --out-rec results/demo_rec.json
"""
from __future__ import annotations

import os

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
from cn_alpr.config import load_config  # noqa: E402
from cn_alpr.pipeline import PlatePipeline  # noqa: E402
from cn_alpr.plate_rules import postprocess_plate  # noqa: E402

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))


def run_pipeline(cfg_path: str, split: str, conf: float, out_path: Path, limit: int | None = None) -> dict:
    cfg = load_config(cfg_path)
    cfg.detector.conf_threshold = float(conf)
    pipe = PlatePipeline.from_config(cfg)
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[split]
    images = sorted(gt.keys())
    if limit:
        images = images[:limit]
    preds: dict[str, list[dict]] = {}
    times: list[float] = []
    for i, img_name in enumerate(images):
        img_path = SRC / split / "images" / img_name
        image = cv2.imread(str(img_path))
        t0 = time.perf_counter()
        results = pipe.recognize(image)
        times.append((time.perf_counter() - t0) * 1000.0)
        plist = []
        for r in results:
            plist.append(
                {
                    "bbox": [float(v) for v in r.box],
                    "score": float(r.detector_score),
                    "class_id": int(r.class_id),
                    "text": r.text,
                    "raw_text": r.raw_text,
                    "confidence": float(r.confidence),
                    "accepted": bool(r.accepted),
                    "reason": r.reason,
                    "color": r.color,
                    "layer": r.layer,
                    "plate_kind": r.plate_kind,
                }
            )
        preds[img_name] = plist
        if (i + 1) % 200 == 0:
            print(f"[{split}] {i+1}/{len(images)} images", flush=True)
    timing = {
        "n": len(times),
        "mean_ms": float(np.mean(times)) if times else 0.0,
        "p50_ms": float(np.percentile(times, 50)) if times else 0.0,
        "p95_ms": float(np.percentile(times, 95)) if times else 0.0,
    }
    payload = {"method": cfg_path, "split": split, "conf": conf, "timing_ms": timing, "images": preds}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print("pipeline timing", timing)
    return payload


def run_oracle(cfg_path: str, split: str, out_path: Path, min_conf: float = 0.80) -> dict:
    cfg = load_config(cfg_path)
    pipe = PlatePipeline.from_config(cfg)
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if r["split"] == split]
    records = []
    times = []
    for i, r in enumerate(rows):
        img = cv2.imread(str(WORK / "rec" / r["path"]))
        t0 = time.perf_counter()
        rec = pipe.recognizer.recognize(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        layer = "double" if int(r["type"]) == 2 else "single"
        accepted, text, validation, reason = postprocess_plate(
            rec.text, rec.confidence, layer=layer, min_confidence=min_conf, require_valid_pattern=True
        )
        records.append(
            {
                "image": r["image"],
                "plate_idx": int(r["plate_idx"]),
                "type": int(r["type"]),
                "clean": bool(int(r["clean"])),
                "gt": r["text"],
                "raw": rec.text,
                "conf": float(rec.confidence),
                "accepted": bool(accepted),
                "text": text,
                "reason": reason,
            }
        )
        if (i + 1) % 1000 == 0:
            print(f"[oracle {split}] {i+1}/{len(rows)}", flush=True)
    timing = {"mean_ms": float(np.mean(times)), "p95_ms": float(np.percentile(times, 95))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"split": split, "min_conf": min_conf, "timing_ms": timing, "records": records}, ensure_ascii=False), encoding="utf-8")
    print("oracle timing", timing)
    return {"timing": timing, "n": len(records)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out-preds", default=None)
    ap.add_argument("--out-rec", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-conf", type=float, default=0.80)
    ap.add_argument("--work-dir", default=None, help="work 目录（默认 work/crpd_double）")
    ap.add_argument("--src-dir", default=None, help="原始数据目录（默认 CRPD_double）")
    args = ap.parse_args()
    global WORK, SRC
    if args.work_dir:
        WORK = Path(args.work_dir)
    if args.src_dir:
        SRC = Path(args.src_dir)
    if args.out_preds:
        run_pipeline(args.config, args.split, args.conf, Path(args.out_preds), args.limit)
    if args.out_rec:
        run_oracle(args.config, args.split, Path(args.out_rec), args.min_conf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
