#!/usr/bin/env python3
"""干净环境下的延迟测量（外部基线侧）：HyperLPR3、FastALPR、ClearLPR 识别。"""
from __future__ import annotations

import os

import csv
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
CL = ROOT / "research" / "clearlpr"
N = 150


ROUNDS = 3


def stats(times):
    return {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}


def multi_round(fn, items):
    """多轮重复测量：每轮对全部样本计一次时，返回汇总（合并所有轮）与每轮均值。"""
    rounds = []
    pooled = []
    for _ in range(ROUNDS):
        ts = []
        for x in items:
            t0 = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t0) * 1000)
        rounds.append(stats(ts))
        pooled.extend(ts)
    out = stats(pooled)
    out["rounds"] = ROUNDS
    out["rounds_mean_ms"] = [r["mean_ms"] for r in rounds]
    out["rounds_p50_ms"] = [r["p50_ms"] for r in rounds]
    out["rounds_p95_ms"] = [r["p95_ms"] for r in rounds]
    out["rounds_mean_std_ms"] = float(np.std(out["rounds_mean_ms"], ddof=1)) if ROUNDS > 1 else 0.0
    return out


def main() -> int:
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    names = sorted(gt.keys())[:N]
    images = [cv2.imread(str(SRC / "test" / "images" / n)) for n in names]
    out = {}

    import hyperlpr3 as lpr3
    catcher = lpr3.LicensePlateCatcher(detect_level=lpr3.DETECT_LEVEL_LOW)
    for im in images[:5]:
        catcher(im)
    out["hyperlpr3"] = multi_round(catcher, images)

    from fast_alpr import ALPR
    alpr = ALPR(detector_model="yolo-v9-t-384-license-plate-end2end", detector_conf_thresh=0.25)
    for im in images[:5]:
        alpr.predict(im)
    out["fastalpr"] = multi_round(alpr.predict, images)

    # ClearLPR 识别（oracle 裁剪）
    spec = importlib.util.spec_from_file_location("_vocab", CL / "tools" / "vocab.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sess = ort.InferenceSession(str(CL / "weights" / "ccpd_cblprd_spatial_auxctc_20261217-222454.onnx"), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    h, w = int(inp.shape[2]), int(inp.shape[3])
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if r["split"] == "test"][:400]
    crops = []
    for r in rows:
        img = cv2.imread(str(WORK / "rec" / r["path"]))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1).astype(np.float32) / 255.0
        crops.append(np.ascontiguousarray(((x * 2 - 1)[None])))
    for c in crops[:10]:
        sess.run(None, {inp.name: c})
    out["clearlpr_rec"] = multi_round(lambda c: sess.run(None, {inp.name: c}), crops)

    (ROOT / "results" / "timing_ext.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in out.items():
        print(f"{k:20s} mean={v['mean_ms']:.2f} p50={v['p50_ms']:.2f} p95={v['p95_ms']:.2f} rounds={[round(x,2) for x in v['rounds_mean_ms']]} std={v['rounds_mean_std_ms']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
