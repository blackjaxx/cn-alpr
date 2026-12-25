#!/usr/bin/env python3
"""图像级 bootstrap 95% 置信区间（B=1000，同一组重采样索引供所有方法共享，便于配对比较）。

- 检测：AP50 / AP50:95 / val 阈值下 F1
- 端到端：P / R / F1（IoU>0.6 且文本完全一致，val 阈值、accepted）
- 识别（oracle，clean）：整牌准确率 / CER
输出 results/bootstrap_ci.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
WORK = ROOT / "work" / "crpd_double"
B = 1000
IOU_THRS = M.IOU_THRS

DET = [("demo", "demo_test_preds.json"), ("classical", "classical_test_preds.json"), ("fastalpr", "fastalpr_test_preds.json"),
       ("hyperlpr3", "hyperlpr_test_preds.json"), ("yolo26n", "yolo26n_test_preds.json")]
E2E = [("hyperlpr3", "hyperlpr_test_preds.json"), ("fastalpr", "fastalpr_test_preds.json"), ("demo", "demo_test_preds.json"),
       ("finetuned", "finetuned_test_preds.json"), ("hybrid", "hybrid_test_preds.json")]
REC = [("demo", "demo_test_rec.json"), ("lprnet32", "lprnet_crpd_test_rec.json"), ("lprnet48", "lprnet_crpd48_test_rec.json"),
       ("clearlpr_ccpd", "clearlpr_ccpd_test_rec.json"), ("clearlpr_cblprd", "clearlpr_cblprd_test_rec.json")]


def ci(samples):
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    return {"mean": float(s.mean()), "std": float(s.std(ddof=1)), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5))}


def main() -> int:
    gt = M.load_gt(WORK, "test")
    imgs = sorted(gt.keys())
    n_img = len(imgs)
    img_index = {im: i for i, im in enumerate(imgs)}
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(0)
    samples = rng.integers(0, n_img, size=(B, n_img))
    counts = np.zeros((B, n_img), dtype=np.int32)
    for b in range(B):
        counts[b] = np.bincount(samples[b], minlength=n_img)
    out: dict = {"B": B, "unit": "image-level bootstrap (recognition: plate-level)", "seed": 0, "methods": {}}

    # ---------------- detection ----------------
    for key, fname in DET:
        preds = json.loads((RES / fname).read_text(encoding="utf-8"))["images"]
        thr = float(summary["detection"][key]["val_thr"])
        recs = {}
        for iou in IOU_THRS:
            rows = []
            n_gt_img = np.zeros(n_img)
            for im in imgs:
                items = gt[im]
                gb = np.array([it["bbox"] for it in items], dtype=np.float64).reshape(-1, 4)
                n_gt_img[img_index[im]] = len(items)
                plist = preds.get(im, [])
                if not plist:
                    continue
                pb = np.array([p["bbox"] for p in plist], dtype=np.float64)
                ps = np.array([float(p["score"]) for p in plist], dtype=np.float64)
                tp, fp, ign = M._match_image(pb, ps, gb, iou)
                gi = np.full(len(ps), img_index[im], dtype=np.int32)
                rows.append((gi, ps, tp, fp, ign))
            if rows:
                recs[iou] = (
                    np.concatenate([r[0] for r in rows]), np.concatenate([r[1] for r in rows]),
                    np.concatenate([r[2] for r in rows]), np.concatenate([r[3] for r in rows]), np.concatenate([r[4] for r in rows]),
                )
            else:
                recs[iou] = (np.zeros(0, np.int32), np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, bool))
        ap50, ap5095, f1s = [], [], []
        for b in range(B):
            c = counts[b]
            n_gt = float(c @ n_gt_img)
            aps = []
            for iou in IOU_THRS:
                gi, ps, tp, fp, ign = recs[iou]
                rep = c[gi]
                if rep.sum() == 0:
                    aps.append(0.0)
                    continue
                s2, t2, f2, i2 = np.repeat(ps, rep), np.repeat(tp, rep), np.repeat(fp, rep), np.repeat(ign, rep)
                aps.append(M._ap_from_arrays(s2, t2, f2, i2, int(round(n_gt))))
            ap50.append(aps[0])
            ap5095.append(float(np.mean(aps)))
            gi, ps, tp, fp, ign = recs[0.5]
            rep = c[gi]
            if rep.sum() == 0:
                f1s.append(0.0)
                continue
            s2, t2, f2, i2 = np.repeat(ps, rep), np.repeat(tp, rep), np.repeat(fp, rep), np.repeat(ign, rep)
            m = M.pr_f1_at_threshold(s2, t2, f2, i2, int(round(n_gt)), thr)
            f1s.append(m["f1"])
        d = summary["detection"][key]
        out["methods"].setdefault(key, {})["detection"] = {
            "ap50": {"point": d["ap50"], **ci(ap50)},
            "ap50_95": {"point": d["ap50_95"], **ci(ap5095)},
            "f1_at_val_thr": {"point": d["at_val_thr"]["f1"], **ci(f1s)},
        }
        print(f"[det] {key:10s} AP50 {d['ap50']:.3f} [{np.percentile(ap50, 2.5):.3f}, {np.percentile(ap50, 97.5):.3f}] "
              f"F1 {d['at_val_thr']['f1']:.3f} [{np.percentile(f1s, 2.5):.3f}, {np.percentile(f1s, 97.5):.3f}]", flush=True)

    # ---------------- e2e ----------------
    for key, fname in E2E:
        preds = json.loads((RES / fname).read_text(encoding="utf-8"))["images"]
        thr = float(summary["e2e"][key]["val_thr"])
        tp_i = np.zeros(n_img); fp_i = np.zeros(n_img); fn_i = np.zeros(n_img)
        for im in imgs:
            items = gt[im]
            gb = np.array([it["bbox"] for it in items], dtype=np.float64).reshape(-1, 4)
            plist = [p for p in preds.get(im, []) if p.get("accepted", True)]
            plist = [p for p in plist if p.get("text") is not None and float(p.get("score", 1.0)) >= thr]
            plist = sorted(plist, key=lambda p: -float(p.get("score", 0.0)))
            matched = np.zeros(len(items), dtype=bool)
            i = img_index[im]
            for p in plist:
                box = np.array(p["bbox"], dtype=np.float64)
                ious = M.bbox_iou(box, gb)
                if len(ious):
                    j = int(np.argmax(ious))
                    if ious[j] >= 0.6 and not matched[j]:
                        matched[j] = True
                        if M._norm_text(p.get("text", "")) == M._norm_text(items[j]["text"]):
                            tp_i[i] += 1
                        else:
                            fp_i[i] += 1
                        continue
                fp_i[i] += 1
            fn_i[i] = int((~matched).sum())
        ps, rs, fs = [], [], []
        for b in range(B):
            c = counts[b]
            tp = float(c @ tp_i); fp = float(c @ fp_i); fn = float(c @ fn_i)
            p = tp / max(tp + fp, 1e-9); r = tp / max(tp + fn, 1e-9)
            ps.append(p); rs.append(r); fs.append(2 * p * r / max(p + r, 1e-9))
        d = summary["e2e"][key]["accepted"]
        out["methods"].setdefault(key, {})["e2e"] = {
            "precision": {"point": d["precision"], **ci(ps)},
            "recall": {"point": d["recall"], **ci(rs)},
            "f1": {"point": d["f1"], **ci(fs)},
        }
        print(f"[e2e] {key:10s} F1 {d['f1']:.3f} [{np.percentile(fs, 2.5):.3f}, {np.percentile(fs, 97.5):.3f}]", flush=True)

    # ---------------- recognition (plate-level) ----------------
    for key, fname in REC:
        recs = [r for r in json.loads((RES / fname).read_text(encoding="utf-8"))["records"] if r["clean"]]
        ok = np.array([r["raw"] == r["gt"] for r in recs], dtype=float)
        cer = np.array([M.levenshtein(r["raw"], r["gt"]) / max(1, len(r["gt"])) for r in recs], dtype=float)
        n = len(recs)
        idx = rng.integers(0, n, size=(B, n))
        accs = ok[idx].mean(axis=1)
        cers = cer[idx].mean(axis=1)
        d = summary["recognition"][key]
        out["methods"].setdefault(key, {})["recognition"] = {
            "exact_raw": {"point": d["exact_raw"], **ci(accs)},
            "cer": {"point": d["cer"], **ci(cers)},
        }
        print(f"[rec] {key:10s} acc {d['exact_raw']:.3f} [{np.percentile(accs, 2.5):.3f}, {np.percentile(accs, 97.5):.3f}] CER {d['cer']:.3f}", flush=True)

    (RES / "bootstrap_ci.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", RES / "bootstrap_ci.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
