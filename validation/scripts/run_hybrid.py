#!/usr/bin/env python3
"""组合方法：YOLO26n（微调）检测 + ClearLPR（CCPD+CBLPRD）识别。"""
from __future__ import annotations

import os

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
CL = ROOT / "research" / "clearlpr"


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
    return np.ascontiguousarray((x * 2.0 - 1.0)[None])


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--det-preds", required=True, help="YOLO26n 预测 JSON（含 images）")
    ap.add_argument("--split", default="test")
    ap.add_argument("--onnx", default=str(CL / "weights" / "ccpd_cblprd_spatial_auxctc_20261217-222454.onnx"))
    ap.add_argument("--out", required=True)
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
    payload = json.loads(Path(args.det_preds).read_text(encoding="utf-8"))
    images_pred = payload["images"]
    out_images = {}
    for img_name, plist in images_pred.items():
        img = cv2.imread(str(SRC / args.split / "images" / img_name))
        if img is None:
            out_images[img_name] = []
            continue
        hh, ww = img.shape[:2]
        new_list = []
        for p in plist:
            x1, y1, x2, y2 = p["bbox"]
            bw, bh = x2 - x1, y2 - y1
            xa, ya = max(0, int(round(x1 - bw * 0.04))), max(0, int(round(y1 - bh * 0.04)))
            xb, yb = min(ww, int(round(x2 + bw * 0.04))), min(hh, int(round(y2 + bh * 0.04)))
            if xb <= xa + 2 or yb <= ya + 2:
                continue
            crop = img[ya:yb, xa:xb]
            x = preprocess(crop, h, w)
            out = sess.run(None, {inp.name: x})[0][0]
            ids = out.argmax(axis=-1).tolist()
            text = vocab.decode_fixed(ids)
            probs = softmax(out)
            active = [float(probs[k, cid]) for k, cid in enumerate(ids) if int(cid) != vocab.blank_id]
            conf = float(np.mean(active)) if active else 0.0
            q = dict(p)
            q["raw_text"] = text
            q["text"] = text
            q["confidence"] = conf
            q["accepted"] = True
            q["reason"] = "ok"
            new_list.append(q)
        out_images[img_name] = new_list
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps({"method": "YOLO26n+ClearLPR", "split": args.split, "timing_ms": payload.get("timing_ms", {}), "images": out_images}, ensure_ascii=False),
        encoding="utf-8",
    )
    print("saved", args.out, sum(len(v) for v in out_images.values()), "preds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
