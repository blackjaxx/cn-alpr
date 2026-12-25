#!/usr/bin/env python3
"""多种子（YOLO26n seed 0/1，LPRNet seed 0/1）与单类检测消融的评测。

- YOLO 种子：test 上检测 AP50 / AP50-95 / F1@0.70；与主 LPRNet32 组合的端到端 F1
- 单类检测器：test 上检测 AP（类别合并为 1 类）
- LPRNet 种子：oracle 识别准确率 / CER（clean）
输出 results/summary_multiseed.json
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
MODELS = ROOT / "work" / "models"
THR = 0.70


def det_predict(onnx: Path, num_classes: int, class_names: list[str]):
    cfg = DetectorConfig(
        model_path=str(onnx), input_size=640, conf_threshold=0.05, iou_threshold=0.45, num_classes=num_classes,
        class_names=class_names, output_format="auto", keypoints=0, providers=["cpu"], max_detections=20,
    )
    det = OnnxYoloDetector(cfg, "/")
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    preds = {}
    for im in sorted(gt.keys()):
        img = cv2.imread(str(SRC / "test" / "images" / im))
        dets = det.detect(img)
        preds[im] = [{"bbox": [float(v) for v in d.box], "score": float(d.score), "class_id": int(d.class_id)} for d in dets]
    return preds, gt


def e2e_predict(onnx: Path):
    cfg = load_config(str(ROOT / "work" / "configs" / "crpd_finetuned.yaml"))
    cfg.detector.model_path = str(onnx)
    cfg.detector.conf_threshold = THR
    pipe = PlatePipeline.from_config(cfg)
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    preds = {}
    for im in sorted(gt.keys()):
        img = cv2.imread(str(SRC / "test" / "images" / im))
        results = pipe.recognize(img)
        preds[im] = [
            {"bbox": [float(v) for v in r.box], "score": float(r.detector_score), "class_id": int(r.class_id), "text": r.text,
             "raw_text": r.raw_text, "confidence": float(r.confidence), "accepted": bool(r.accepted), "reason": r.reason}
            for r in results
        ]
    return preds, gt


def main() -> int:
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    out: dict = {"detection": {}, "e2e": {}, "recognition": {}, "threshold": THR}

    # 主结果（seed 42）
    out["detection"]["yolo26n_seed42"] = {"ap50": summary["detection"]["yolo26n"]["ap50"], "ap50_95": summary["detection"]["yolo26n"]["ap50_95"],
                                          "f1_at_thr": summary["detection"]["yolo26n"]["at_val_thr"]["f1"]}
    out["e2e"]["seed42"] = {"f1": summary["e2e"]["finetuned"]["accepted"]["f1"], "precision": summary["e2e"]["finetuned"]["accepted"]["precision"],
                            "recall": summary["e2e"]["finetuned"]["accepted"]["recall"]}
    out["recognition"]["lprnet32_seed42"] = {"exact_raw": summary["recognition"]["lprnet32"]["exact_raw"], "cer": summary["recognition"]["lprnet32"]["cer"], "n": summary["recognition"]["lprnet32"]["n"]}

    for s in [0, 1]:
        onnx = MODELS / f"yolo26n_crpd_seed{s}.onnx"
        if not onnx.exists():
            print("skip seed", s, "(onnx missing)")
            continue
        preds, gt = det_predict(onnx, 2, ["single", "double"])
        (RES / f"yolo26n_seed{s}_test_preds.json").write_text(json.dumps({"split": "test", "images": preds}, ensure_ascii=False), encoding="utf-8")
        d = M.evaluate_detection(preds, gt, score_thr=0.5)
        sc, tp, fp, ign, n_gt = M._collect(preds, gt, 0.5)
        at = M.pr_f1_at_threshold(sc, tp, fp, ign, n_gt, THR)
        out["detection"][f"yolo26n_seed{s}"] = {"ap50": d["ap50"], "ap50_75": d["ap75"], "ap50_95": d["ap50_95"], "f1_at_thr": at["f1"], "precision": at["precision"], "recall": at["recall"]}
        print(f"[seed{s} det] AP50={d['ap50']:.4f} AP50-95={d['ap50_95']:.4f} F1@0.70={at['f1']:.4f}", flush=True)
        e_preds, _ = e2e_predict(onnx)
        (RES / f"finetuned_seed{s}_test_preds.json").write_text(json.dumps({"split": "test", "images": e_preds}, ensure_ascii=False), encoding="utf-8")
        e = M.evaluate_e2e(e_preds, gt, iou_thr=0.6, use_accepted=True, score_thr=THR)
        out["e2e"][f"seed{s}"] = {"f1": e["f1"], "precision": e["precision"], "recall": e["recall"], "tp": e["tp"], "fp": e["fp"], "fn": e["fn"]}
        print(f"[seed{s} e2e] P={e['precision']:.4f} R={e['recall']:.4f} F1={e['f1']:.4f}", flush=True)

    for s in [0, 1]:
        f = RES / f"lprnet_crpd_seed{s}_test_rec.json"
        if not f.exists():
            continue
        r = M.evaluate_recognition(json.loads(f.read_text(encoding="utf-8"))["records"], clean_only=True)
        out["recognition"][f"lprnet32_seed{s}"] = {"exact_raw": r["exact_raw"], "cer": r["cer"], "n": r["n"]}
        print(f"[rec seed{s}] exact={r['exact_raw']:.4f} CER={r['cer']:.4f}")

    # 单类检测消融
    onnx = MODELS / "yolo26n_crpd_singlecls.onnx"
    if onnx.exists():
        preds, gt = det_predict(onnx, 1, ["plate"])
        (RES / "yolo26n_singlecls_test_preds.json").write_text(json.dumps({"split": "test", "images": preds}, ensure_ascii=False), encoding="utf-8")
        d = M.evaluate_detection(preds, gt, score_thr=0.5)
        sc, tp, fp, ign, n_gt = M._collect(preds, gt, 0.5)
        at = M.pr_f1_at_threshold(sc, tp, fp, ign, n_gt, THR)
        out["detection"]["yolo26n_singlecls"] = {"ap50": d["ap50"], "ap50_75": d["ap75"], "ap50_95": d["ap50_95"], "f1_at_thr": at["f1"], "precision": at["precision"], "recall": at["recall"]}
        print(f"[singlecls det] AP50={d['ap50']:.4f} AP50-95={d['ap50_95']:.4f} F1@0.70={at['f1']:.4f}")

    def agg(vals):
        a = np.array(vals, dtype=float)
        return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "min": float(a.min()), "max": float(a.max()), "n": len(a)}

    out["aggregate"] = {
        "detection_ap50": agg([out["detection"][k]["ap50"] for k in ["yolo26n_seed42", "yolo26n_seed0", "yolo26n_seed1"] if k in out["detection"]]),
        "detection_ap50_95": agg([out["detection"][k]["ap50_95"] for k in ["yolo26n_seed42", "yolo26n_seed0", "yolo26n_seed1"] if k in out["detection"]]),
        "e2e_f1": agg([out["e2e"][k]["f1"] for k in ["seed42", "seed0", "seed1"] if k in out["e2e"]]),
        "recognition_exact": agg([out["recognition"][k]["exact_raw"] for k in ["lprnet32_seed42", "lprnet32_seed0", "lprnet32_seed1"] if k in out["recognition"]]),
    }
    (RES / "summary_multiseed.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("aggregate:", json.dumps(out["aggregate"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
