#!/usr/bin/env python3
"""评测 CRPD_single test（跨数据集）上的检测 / 端到端 / 识别（oracle）结果。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WORK = ROOT / "work" / "crpd_single"

# 阈值沿用 CRPD_double val 上选定的值，避免在新测试集上调参
THR = {"yolo26n": 0.70, "hyperlpr3": 0.85, "finetuned": 0.70, "hybrid": 0.70}


def main() -> int:
    gt = M.load_gt(WORK, "test")
    out: dict = {"split": "CRPD_single/test", "threshold_policy": "thresholds selected on CRPD_double val, fixed here", "detection": {}, "e2e": {}, "recognition": {}}

    payload = json.loads((RES / "single_yolo26n_preds.json").read_text(encoding="utf-8"))
    d = M.evaluate_detection(payload["images"], gt, score_thr=0.5)
    s, tp, fp, ign, n_gt = M._collect(payload["images"], gt, 0.5)
    at = M.pr_f1_at_threshold(s, tp, fp, ign, n_gt, THR["yolo26n"])
    d.update({"val_thr": THR["yolo26n"], "at_val_thr": at, "timing_ms": payload.get("timing_ms", {})})
    out["detection"]["yolo26n"] = d
    print(f"[single det] AP50={d['ap50']:.3f} AP50-95={d['ap50_95']:.3f} F1@0.70={at['f1']:.3f}")

    for key, fname in [("hyperlpr3", "single_hyperlpr3_preds.json"), ("finetuned", "single_finetuned_preds.json"), ("hybrid", "single_hybrid_preds.json")]:
        payload = json.loads((RES / fname).read_text(encoding="utf-8"))
        e = M.evaluate_e2e(payload["images"], gt, iou_thr=0.6, use_accepted=True, score_thr=THR[key])
        e["val_thr"] = THR[key]
        e["timing_ms"] = payload.get("timing_ms", {})
        out["e2e"][key] = e
        print(f"[single e2e] {key:10s} P={e['precision']:.3f} R={e['recall']:.3f} F1={e['f1']:.3f} (tp={e['tp']} fp={e['fp']} fn={e['fn']})")

    for key, fname in [("lprnet32", "single_lprnet32_rec.json"), ("clearlpr_cblprd", "single_clearlpr_cblprd_rec.json")]:
        recs = json.loads((RES / fname).read_text(encoding="utf-8"))["records"]
        r = M.evaluate_recognition(recs, clean_only=True)
        ch = [x for x in recs if x["clean"] and x["gt"].startswith("桂")]
        yun = [x for x in recs if x["clean"] and x["gt"].startswith("云")]
        chuan = [x for x in recs if x["clean"] and x["gt"].startswith("川")]
        r["by_province"] = {
            "桂": {"n": len(ch), "exact": sum(x["raw"] == x["gt"] for x in ch) / max(1, len(ch))},
            "云": {"n": len(yun), "exact": sum(x["raw"] == x["gt"] for x in yun) / max(1, len(yun))},
            "川": {"n": len(chuan), "exact": sum(x["raw"] == x["gt"] for x in chuan) / max(1, len(chuan))},
        }
        out["recognition"][key] = r
        print(f"[single rec] {key:16s} n={r['n']} exact={r['exact_raw']:.4f} CER={r['cer']:.4f} 桂={r['by_province']['桂']['exact']:.3f} 云={r['by_province']['云']['exact']:.3f} 川={r['by_province']['川']['exact']:.3f}")

    (RES / "summary_single.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", RES / "summary_single.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
