#!/usr/bin/env python3
"""ClearLPR 预训练模型（CCPD-only 与 CCPD+CBLPRD 两版权重）在 CRPD oracle 裁剪上的零样本评测。"""
from __future__ import annotations

import os

import argparse
import csv
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
CL = Path(__file__).resolve().parents[1] / "research" / "clearlpr"


def load_vocab():
    spec = importlib.util.spec_from_file_location("_vocab", CL / "tools" / "vocab.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PlateVocab()


def preprocess(bgr: np.ndarray, h: int, w: int) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    interp = cv2.INTER_AREA if rgb.shape[1] > w else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (w, h), interpolation=interp)
    x = resized.transpose(2, 0, 1).astype(np.float32) / 255.0
    x = x * 2.0 - 1.0
    return np.ascontiguousarray(x[None])


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--work-dir", default=None, help="work 目录（默认 work/crpd_double）")
    ap.add_argument("--src-dir", default=None, help="原始数据目录（默认 CRPD_double）")
    args = ap.parse_args()
    global WORK, SRC
    if args.work_dir:
        WORK = Path(args.work_dir)
    if args.src_dir:
        SRC = Path(args.src_dir)
    vocab = load_vocab()
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    h, w = int(inp.shape[2]), int(inp.shape[3])
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[args.split]
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if r["split"] == args.split]
    records = []
    times = []
    for i, r in enumerate(rows):
        if int(r["type"]) == 2:
            # 双层牌：ClearLPR 端到端识别双层，给未拼接的原始裁剪
            items = gt[r["image"]]
            item = items[int(r["plate_idx"])]
            x1, y1, x2, y2 = item["bbox"]
            bw, bh = x2 - x1, y2 - y1
            img_full = cv2.imread(str(SRC / args.split / "images" / r["image"]))
            xa, ya = max(0, int(x1 - bw * 0.04)), max(0, int(y1 - bh * 0.04))
            xb, yb = min(img_full.shape[1], int(x2 + bw * 0.04)), min(img_full.shape[0], int(y2 + bh * 0.04))
            crop = img_full[ya:yb, xa:xb]
        else:
            crop = cv2.imread(str(WORK / "rec" / r["path"]))
        x = preprocess(crop, h, w)
        t0 = time.perf_counter()
        out = sess.run(None, {inp.name: x})[0][0]  # (8, C)
        times.append((time.perf_counter() - t0) * 1000.0)
        ids = out.argmax(axis=-1).tolist()
        text = vocab.decode_fixed(ids)
        probs = softmax(out)
        active = [float(probs[k, cid]) for k, cid in enumerate(ids) if int(cid) != vocab.blank_id]
        conf = float(np.mean(active)) if active else 0.0
        records.append(
            {
                "image": r["image"],
                "plate_idx": int(r["plate_idx"]),
                "type": int(r["type"]),
                "clean": bool(int(r["clean"])),
                "gt": r["text"],
                "raw": text,
                "conf": conf,
                "accepted": True,
                "text": text,
                "reason": "ok",
            }
        )
        if (i + 1) % 1000 == 0:
            print(f"[clearlpr {args.split}] {i+1}/{len(rows)}", flush=True)
    timing = {"mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"tag": args.tag, "split": args.split, "timing_ms": timing, "records": records}, ensure_ascii=False), encoding="utf-8")
    print("timing", timing)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
