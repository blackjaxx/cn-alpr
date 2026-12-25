#!/usr/bin/env python3
"""同分布对照评测：在 CRPD_double train 留出的 test_in（800 图 / 1600 牌）上评估
在 fit（2800 图）上重新训练的检测器与识别器。

输出 results/indist_{yolo26n_preds,finetuned_preds}.json 与 results/summary_indist.json
"""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cn_alpr.config import DetectorConfig, load_config  # noqa: E402
from cn_alpr.detector import OnnxYoloDetector  # noqa: E402
from cn_alpr.pipeline import PlatePipeline  # noqa: E402
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WORK = ROOT / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
THR = 0.70


def main() -> int:
    split = json.loads((WORK / "indist" / "split.json").read_text(encoding="utf-8"))
    gt_train = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["train"]
    test_imgs = sorted(split["test_in"])
    gt = {im: gt_train[im] for im in test_imgs}
    print("test_in images", len(test_imgs), "plates", sum(len(v) for v in gt.values()))

    # 1) 检测（conf 0.05，用于 AP）
    cfg = DetectorConfig(
        model_path=str(ROOT / "work" / "models" / "yolo26n_crpd_indist.onnx"), input_size=640, conf_threshold=0.05,
        iou_threshold=0.45, num_classes=2, class_names=["single", "double"], output_format="auto", keypoints=0,
        providers=["cpu"], max_detections=20,
    )
    det = OnnxYoloDetector(cfg, "/")
    preds = {}
    times = []
    for im in test_imgs:
        img = cv2.imread(str(SRC / "train" / "images" / im))
        t0 = time.perf_counter()
        dets = det.detect(img)
        times.append((time.perf_counter() - t0) * 1000)
        preds[im] = [{"bbox": [float(v) for v in d.box], "score": float(d.score), "class_id": int(d.class_id)} for d in dets]
    timing = {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    (RES / "indist_yolo26n_preds.json").write_text(json.dumps({"split": "test_in", "timing_ms": timing, "images": preds}, ensure_ascii=False), encoding="utf-8")
    d = M.evaluate_detection(preds, gt, score_thr=0.5)
    s, tp, fp, ign, n_gt = M._collect(preds, gt, 0.5)
    at = M.pr_f1_at_threshold(s, tp, fp, ign, n_gt, THR)
    d.update({"val_thr": THR, "at_val_thr": at, "timing_ms": timing})
    print(f"[indist det] AP50={d['ap50']:.3f} AP50-95={d['ap50_95']:.3f} F1@0.70={at['f1']:.3f}")

    # 2) 端到端（YOLO26n-indist + LPRNet-indist，conf 0.70）
    cfg2 = load_config(str(ROOT / "work" / "configs" / "crpd_indist.yaml"))
    cfg2.detector.conf_threshold = THR
    pipe = PlatePipeline.from_config(cfg2)
    preds_e2e = {}
    times = []
    for im in test_imgs:
        img = cv2.imread(str(SRC / "train" / "images" / im))
        t0 = time.perf_counter()
        results = pipe.recognize(img)
        times.append((time.perf_counter() - t0) * 1000)
        preds_e2e[im] = [
            {"bbox": [float(v) for v in r.box], "score": float(r.detector_score), "class_id": int(r.class_id), "text": r.text,
             "raw_text": r.raw_text, "confidence": float(r.confidence), "accepted": bool(r.accepted), "reason": r.reason}
            for r in results
        ]
    timing2 = {"n": len(times), "mean_ms": float(np.mean(times)), "p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    (RES / "indist_finetuned_preds.json").write_text(json.dumps({"split": "test_in", "timing_ms": timing2, "images": preds_e2e}, ensure_ascii=False), encoding="utf-8")
    e = M.evaluate_e2e(preds_e2e, gt, iou_thr=0.6, use_accepted=True, score_thr=THR)
    e["val_thr"] = THR
    e["timing_ms"] = timing2
    print(f"[indist e2e] P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1']:.3f} tp={e['tp']} fp={e['fp']} fn={e['fn']}")

    # 3) 识别（oracle）
    recs = {}
    for key, fname in [("lprnet32_full_on_test_in", "lprnet_crpd_test_in_rec.json"), ("lprnet_indist_on_test_in", "lprnet_indist_test_in_rec.json"),
                       ("lprnet_indist_on_test", "lprnet_indist_test_rec.json")]:
        r = M.evaluate_recognition(json.loads((RES / fname).read_text(encoding="utf-8"))["records"], clean_only=True)
        recs[key] = r
        print(f"[indist rec] {key:26s} n={r['n']} exact={r['exact_raw']:.4f} CER={r['cer']:.4f}")

    out = {
        "split": "CRPD_double train 留出 test_in（800 图 / 1600 牌，clean 1525；与 fit 同省分布，seed 0）",
        "threshold_policy": "same thresholds as main pipeline (0.70 on val, 0.80 min_conf); models retrained on fit 2800 images",
        "detection": {"yolo26n": d},
        "e2e": {"finetuned": e},
        "recognition": recs,
    }
    (RES / "summary_indist.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", RES / "summary_indist.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
