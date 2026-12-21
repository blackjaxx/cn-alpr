#!/usr/bin/env python3
"""在带标注的数据集上做端到端评估。

数据格式（与 training/synthesize.py 输出一致）：
  <dataset>/det/images/<split>/*.jpg
  <dataset>/det/annotations.csv:
      image,split,class_id,x1,y1,x2,y2,text,layer,kind

用法：
  python scripts/evaluate.py --dataset data/synthetic --split val
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cn_alpr.config import load_config  # noqa: E402
from cn_alpr.image_ops import box_iou  # noqa: E402
from cn_alpr.pipeline import PlatePipeline  # noqa: E402


def _match_boxes(gt_boxes: list[list[float]], det_boxes: list[list[float]], iou_thr: float = 0.5):
    """贪心匹配，返回 (tp, fp, fn)。"""
    used = [False] * len(det_boxes)
    tp = 0
    for g in gt_boxes:
        g_arr = np.asarray(g, dtype=float)
        best_iou, best_j = 0.0, -1
        for j, d in enumerate(det_boxes):
            if used[j]:
                continue
            iou = float(box_iou(g_arr, np.asarray([d], dtype=float))[0])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thr:
            used[best_j] = True
            tp += 1
    fp = sum(1 for u in used if not u)
    fn = len(gt_boxes) - tp
    return tp, fp, fn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CN-ALPR 端到端评估")
    p.add_argument("--dataset", required=True, help="数据集目录（含 det/annotations.csv）")
    p.add_argument("--split", default="val")
    p.add_argument("--config", default=None)
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    ds = Path(args.dataset)
    ann_path = ds / "det" / "annotations.csv"
    if not ann_path.exists():
        print(f"缺少标注文件: {ann_path}", file=sys.stderr)
        return 2
    gt: dict[str, list[dict]] = defaultdict(list)
    for row in csv.DictReader(open(ann_path, encoding="utf-8")):
        if row["split"] == args.split:
            gt[row["image"]].append(row)
    if not gt:
        print(f"split={args.split} 没有样本", file=sys.stderr)
        return 2

    cfg = load_config(args.config)
    pipe = PlatePipeline.from_config(cfg)
    img_dir = ds / "det" / "images" / args.split

    tp = fp = fn = 0
    tot_gt = tot_det = tot_acc = plate_exact = image_exact = 0
    reasons: Counter = Counter()
    times: list[float] = []
    for image_name, rows in sorted(gt.items()):
        img_path = img_dir / image_name
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[warn] 无法读取 {img_path}", file=sys.stderr)
            continue
        t0 = time.perf_counter()
        results = pipe.recognize(img)
        times.append((time.perf_counter() - t0) * 1000.0)
        gt_boxes = [[float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])] for r in rows]
        det_boxes = [list(r.box) for r in results]
        a, b, c = _match_boxes(gt_boxes, det_boxes)
        tp += a
        fp += b
        fn += c
        tot_gt += len(rows)
        tot_det += len(results)
        accepted = [r for r in results if r.accepted]
        tot_acc += len(accepted)
        for r in results:
            if not r.accepted:
                reasons[r.reason] += 1
        gt_texts = sorted(r["text"] for r in rows)
        pred_texts = sorted(r.text for r in accepted)
        plate_exact += sum((Counter(pred_texts) & Counter(gt_texts)).values())
        if gt_texts == pred_texts:
            image_exact += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    summary = {
        "split": args.split,
        "images": len(gt),
        "gt_plates": tot_gt,
        "detections": tot_det,
        "accepted": tot_acc,
        "detection": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4), "recall": round(recall, 4),
        },
        "plate_exact": plate_exact,
        "plate_exact_rate": round(plate_exact / max(1, tot_gt), 4),
        "image_exact": image_exact,
        "image_exact_rate": round(image_exact / max(1, len(gt)), 4),
        "reject_reasons": dict(reasons),
        "latency_ms": {
            "mean": round(float(np.mean(times)), 2),
            "p50": round(float(np.percentile(times, 50)), 2),
            "p95": round(float(np.percentile(times, 95)), 2),
        },
        "note": "Synthetic/annotated dataset only; not a real-world accuracy claim.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
