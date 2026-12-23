#!/usr/bin/env python3
"""干净环境下的延迟测量（本项目侧）：演示/微调管线、传统 CV、检测器、识别器。"""
from __future__ import annotations

import os

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cn_alpr.config import RecognizerConfig, load_config  # noqa: E402
from cn_alpr.detector import OnnxYoloDetector  # noqa: E402
from cn_alpr.pipeline import PlatePipeline  # noqa: E402
from cn_alpr.recognizer import OnnxLprnetRecognizer  # noqa: E402
import run_classical  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
N = 150


def stats(times):
    return {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def main() -> int:
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    names = sorted(gt.keys())[:N]
    images = [cv2.imread(str(SRC / "test" / "images" / n)) for n in names]
    out = {}

    # 演示管线
    cfg = load_config(str(CN_ALPR / "configs" / "default.yaml"))
    pipe = PlatePipeline.from_config(cfg)
    for im in images[:5]:
        pipe.recognize(im)
    ts = []
    for im in images:
        t0 = time.perf_counter(); pipe.recognize(im); ts.append((time.perf_counter() - t0) * 1000)
    out["demo_pipeline"] = stats(ts)

    # 微调管线
    cfg2 = load_config(str(ROOT / "work" / "configs" / "crpd_finetuned.yaml"))
    pipe2 = PlatePipeline.from_config(cfg2)
    for im in images[:5]:
        pipe2.recognize(im)
    ts = []
    for im in images:
        t0 = time.perf_counter(); pipe2.recognize(im); ts.append((time.perf_counter() - t0) * 1000)
    out["finetuned_pipeline"] = stats(ts)

    # 微调检测器单跑
    det = pipe2.detector
    for im in images[:5]:
        det.detect(im)
    ts = []
    for im in images:
        t0 = time.perf_counter(); det.detect(im); ts.append((time.perf_counter() - t0) * 1000)
    out["yolo26n_det"] = stats(ts)

    # 传统 CV
    for im in images[:5]:
        run_classical.detect_classical(im)
    ts = []
    for im in images:
        t0 = time.perf_counter(); run_classical.detect_classical(im); ts.append((time.perf_counter() - t0) * 1000)
    out["classical"] = stats(ts)

    # 识别器（oracle crops，按牌）
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if r["split"] == "test"][:400]
    crops = [cv2.imread(str(WORK / "rec" / r["path"])) for r in rows]
    for tag, onnx, meta in [
        ("lprnet32", "work/models/lprnet_crpd.onnx", "work/models/lprnet_crpd.meta.json"),
        ("lprnet48", "work/models/lprnet_crpd48.onnx", "work/models/lprnet_crpd48.meta.json"),
        ("demo_rec", str(CN_ALPR / "models" / "lprnet.onnx"), str(CN_ALPR / "models" / "lprnet_meta.json")),
    ]:
        rec = OnnxLprnetRecognizer(RecognizerConfig(model_path=str((ROOT / onnx).resolve()) if not onnx.startswith("/") else onnx,
                                                    meta_path=str((ROOT / meta).resolve()) if not meta.startswith("/") else meta), "/")
        for c in crops[:10]:
            rec.recognize(c)
        ts = []
        for c in crops:
            t0 = time.perf_counter(); rec.recognize(c); ts.append((time.perf_counter() - t0) * 1000)
        out[tag] = stats(ts)

    (ROOT / "results" / "timing_ours.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:20s} mean={v['mean_ms']:.2f} p50={v['p50_ms']:.2f} p95={v['p95_ms']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
