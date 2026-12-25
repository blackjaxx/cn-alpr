#!/usr/bin/env python3
"""把干净环境测得的延迟写入 summary.json。"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
s = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
o = json.loads((RES / "timing_ours.json").read_text(encoding="utf-8"))
e = json.loads((RES / "timing_ext.json").read_text(encoding="utf-8"))
s["detection"]["demo"]["timing_ms"] = o["demo_pipeline"]
s["detection"]["classical"]["timing_ms"] = o["classical"]
s["detection"]["yolo26n"]["timing_ms"] = o["yolo26n_det"]
s["detection"]["hyperlpr3"]["timing_ms"] = e["hyperlpr3"]
s["detection"]["fastalpr"]["timing_ms"] = e["fastalpr"]
s["e2e"]["demo"]["timing_ms"] = o["demo_pipeline"]
s["e2e"]["finetuned"]["timing_ms"] = o["finetuned_pipeline"]
s["e2e"]["hyperlpr3"]["timing_ms"] = e["hyperlpr3"]
s["e2e"]["fastalpr"]["timing_ms"] = e["fastalpr"]
det_ms = o["yolo26n_det"]["mean_ms"]; rec_ms = e["clearlpr_rec"]["mean_ms"]
s["e2e"]["hybrid"]["timing_ms"] = {"n": o["yolo26n_det"]["n"], "mean_ms": det_ms + 2.4 * rec_ms, "p50_ms": det_ms + 2.4 * rec_ms, "p95_ms": o["yolo26n_det"]["p95_ms"] + 2.4 * e["clearlpr_rec"]["p95_ms"], "estimated": True}
s["recognition"]["demo"]["timing_ms"] = o["demo_rec"]
s["recognition"]["lprnet32"]["timing_ms"] = o["lprnet32"]
s["recognition"]["lprnet48"]["timing_ms"] = o["lprnet48"]
s["recognition"]["clearlpr_ccpd"]["timing_ms"] = e["clearlpr_rec"]
s["recognition"]["clearlpr_cblprd"]["timing_ms"] = e["clearlpr_rec"]
s["timing_note"] = "clean timing on Apple M4 Max CPU (ONNX Runtime), 3 rounds x 150 test images / 400 crops, no concurrent training; mean/p50/p95 pooled over rounds, rounds_mean_std_ms = std of per-round means; hybrid estimated as detector + 2.4 x ClearLPR per-plate"
(RES / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
print("patched timing")
