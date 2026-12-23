#!/usr/bin/env python3
"""汇总所有方法的预测文件，计算检测 / 端到端 / 识别指标并落盘。

阈值选择：每个带分数的检测方法在 val 上选 F1 最大的置信度阈值，再固定用于 test 的
检测 P/R/F1 与端到端评测；AP 与 PR 曲线不依赖阈值。
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def rpath(name: str) -> Path:
    """优先读取 results/ 下的新结果；否则读取随仓库分发的 results/raw/ 原始输出。"""
    p = RES / name
    return p if p.exists() else RES / "raw" / name
WORK = ROOT / "work" / "crpd_double"

DET_METHODS = [
    ("demo", "cn-alpr 演示检测器（YOLO26n，合成数据 zero-shot）", "demo_test_preds.json", "demo_val_preds.json", "zero-shot"),
    ("classical", "传统 CV（HSV 颜色 + 形态学 + 轮廓）", "classical_test_preds.json", "classical_val_preds.json", "传统方法"),
    ("fastalpr", "FastALPR 检测器（YOLOv9-t，zero-shot）", "fastalpr_test_preds.json", "fastalpr_val_preds.json", "zero-shot"),
    ("hyperlpr3", "HyperLPR3 检测头（zero-shot）", "hyperlpr_test_preds.json", "hyperlpr_val_preds.json", "zero-shot"),
    ("yolo26n", "YOLO26n 微调（CRPD train）", "yolo26n_test_preds.json", "yolo26n_val_preds.json", "fine-tuned"),
]

E2E_METHODS = [
    ("hyperlpr3", "HyperLPR3 端到端（zero-shot）", "hyperlpr_test_preds.json", "hyperlpr_val_preds.json", "zero-shot"),
    ("fastalpr", "FastALPR（检测 + 拉丁 OCR，zero-shot）", "fastalpr_test_preds.json", "fastalpr_val_preds.json", "zero-shot"),
    ("demo", "cn-alpr 演示管线（合成权重）", "demo_test_preds.json", "demo_val_preds.json", "zero-shot"),
    ("finetuned", "cn-alpr 微调管线（YOLO26n + LPRNet32）", "finetuned_test_preds.json", "finetuned_val_preds.json", "fine-tuned"),
    ("hybrid", "YOLO26n 微调检测 + ClearLPR 识别", "hybrid_test_preds.json", "hybrid_val_preds.json", "fine-tuned"),
]

REC_METHODS = [
    ("demo", "cn-alpr 演示识别器（合成数据 zero-shot）", "demo_test_rec.json", "zero-shot"),
    ("lprnet32", "LPRNet-CN 微调（32×128）", "lprnet_crpd_test_rec.json", "fine-tuned"),
    ("lprnet48", "LPRNet-CN 微调（48×160）", "lprnet_crpd48_test_rec.json", "fine-tuned"),
    ("clearlpr_ccpd", "ClearLPR（CCPD 训练，zero-shot）", "clearlpr_ccpd_test_rec.json", "zero-shot"),
    ("clearlpr_cblprd", "ClearLPR（CCPD+CBLPRD 训练，zero-shot）", "clearlpr_cblprd_test_rec.json", "zero-shot"),
]


def pick_val_thr(val_file: Path, gt_val: dict) -> tuple[float, dict | None]:
    if not val_file.exists():
        return 0.5, None
    payload = json.loads(val_file.read_text(encoding="utf-8"))
    res = M.evaluate_detection(payload["images"], gt_val, score_thr=0.5)
    return float(res["best_f1"]["conf"]), res


def main() -> int:
    gt = M.load_gt(WORK, "test")
    gt_val = M.load_gt(WORK, "val")
    summary = {"detection": {}, "detection_val": {}, "e2e": {}, "recognition": {}}

    for key, name, fname, vname, kind in DET_METHODS:
        path = rpath(fname)
        if not path.exists():
            print("skip missing", fname)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        preds = payload["images"]
        res = M.evaluate_detection(preds, gt, score_thr=0.5)
        thr, val_res = pick_val_thr(rpath(vname), gt_val)
        s, tp, fp, ign, n_gt = M._collect(preds, gt, 0.5)
        at_val = M.pr_f1_at_threshold(s, tp, fp, ign, n_gt, thr)
        res.update({"name": name, "kind": kind, "timing_ms": payload.get("timing_ms", {}),
                    "n_preds": int(sum(len(v) for v in preds.values())), "val_thr": thr, "at_val_thr": at_val})
        summary["detection"][key] = res
        if val_res is not None:
            summary["detection_val"][key] = {"ap50": val_res["ap50"], "ap50_95": val_res["ap50_95"], "best_f1": val_res["best_f1"]}
        print(f"[det] {key:10s} AP50={res['ap50']:.3f} AP50-95={res['ap50_95']:.3f} val_thr={thr:.2f} P={at_val['precision']:.3f} R={at_val['recall']:.3f} F1={at_val['f1']:.3f}")

    for key, name, fname, vname, kind in E2E_METHODS:
        path = rpath(fname)
        if not path.exists():
            print("skip missing", fname)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        preds = payload["images"]
        thr, _ = pick_val_thr(rpath(vname), gt_val)
        res = {
            "name": name,
            "kind": kind,
            "timing_ms": payload.get("timing_ms", {}),
            "val_thr": thr,
            "accepted": M.evaluate_e2e(preds, gt, 0.6, use_accepted=True, score_thr=thr),
            "raw": M.evaluate_e2e(preds, gt, 0.6, use_accepted=False, score_thr=thr),
            "accepted_default": M.evaluate_e2e(preds, gt, 0.6, use_accepted=True, score_thr=0.0),
            "raw_default": M.evaluate_e2e(preds, gt, 0.6, use_accepted=False, score_thr=0.0),
            "n_preds": int(sum(len(v) for v in preds.values())),
        }
        summary["e2e"][key] = res
        a = res["accepted"]
        print(f"[e2e] {key:10s} thr={thr:.2f} accepted P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f} | raw P={res['raw']['precision']:.3f} R={res['raw']['recall']:.3f} F1={res['raw']['f1']:.3f}")

    for key, name, fname, kind in REC_METHODS:
        path = rpath(fname)
        if not path.exists():
            print("skip missing", fname)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        recs = payload["records"]
        res = M.evaluate_recognition(recs, clean_only=True)
        res_all = M.evaluate_recognition(recs, clean_only=False)
        res["name"] = name
        res["kind"] = kind
        res["all_exact_raw"] = res_all["exact_raw"]
        res["all_n"] = res_all["n"]
        res["timing_ms"] = payload.get("timing_ms", {})
        summary["recognition"][key] = res
        print(f"[rec] {key:16s} exact={res['exact_raw']:.4f} CER={res['cer']:.4f} acc={res['accepted']:.3f} acc|acc={res['accepted_acc']:.4f}")

    (RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(RES / "detection_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "kind", "AP50", "AP75", "AP50-95", "val_thr", "P@val_thr", "R@val_thr", "F1@val_thr", "P@0.5", "R@0.5", "F1@0.5", "best_F1(test)", "n_preds", "mean_ms"])
        for key, r in summary["detection"].items():
            a, b = r["at_val_thr"], r["at_score_thr"]
            w.writerow([r["name"], r["kind"], round(r["ap50"], 4), round(r["ap75"], 4), round(r["ap50_95"], 4), round(r["val_thr"], 2),
                        round(a["precision"], 4), round(a["recall"], 4), round(a["f1"], 4),
                        round(b["precision"], 4), round(b["recall"], 4), round(b["f1"], 4),
                        round(r["best_f1"]["f1"], 4), r["n_preds"], round(r["timing_ms"].get("mean_ms", 0), 2)])
    with open(RES / "e2e_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "kind", "val_thr", "accepted_P", "accepted_R", "accepted_F1", "raw_P", "raw_R", "raw_F1", "default_accepted_F1", "default_raw_F1", "mean_ms"])
        for key, r in summary["e2e"].items():
            a, b = r["accepted"], r["raw"]
            w.writerow([r["name"], r["kind"], round(r["val_thr"], 2), round(a["precision"], 4), round(a["recall"], 4), round(a["f1"], 4),
                        round(b["precision"], 4), round(b["recall"], 4), round(b["f1"], 4),
                        round(r["accepted_default"]["f1"], 4), round(r["raw_default"]["f1"], 4),
                        round(r["timing_ms"].get("mean_ms", 0), 2)])
    with open(RES / "recognition_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "kind", "n_clean", "exact", "CER", "accepted", "accepted_acc", "coverage_exact", "all_exact", "mean_ms"])
        for key, r in summary["recognition"].items():
            w.writerow([r["name"], r["kind"], r["n"], round(r["exact_raw"], 4), round(r["cer"], 4), round(r["accepted"], 4),
                        round(r["accepted_acc"], 4), round(r["coverage_exact"], 4), round(r["all_exact_raw"], 4),
                        round(r["timing_ms"].get("mean_ms", 0), 2)])
    print("saved summary.json and csv tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
