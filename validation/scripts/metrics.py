"""CRPD_double 验证统一评测库。

- 检测：COCO 风格 AP@0.5 / AP@0.5:0.95（101 点插值）、P/R/F1、PR 曲线、F1-置信度曲线、
        按目标尺寸/车牌类型分层召回。
- 端到端：CRPD 官方口径（IoU>0.6 且文本完全一致）的 R/P/F，支持"仅接受结果"与"原始输出"两种。
- 识别（oracle 裁剪）：整牌准确率、CER、按类型/长度分组、置信度分箱、覆盖率-准确率曲线。
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

IOU_THRS = [round(0.5 + 0.05 * i, 2) for i in range(10)]


# ----------------------------------------------------------------------------
# 基础几何
# ----------------------------------------------------------------------------
def bbox_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    a1 = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-9)


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ----------------------------------------------------------------------------
# GT 读取
# ----------------------------------------------------------------------------
def load_gt(work_dir: str | Path, split: str = "test") -> dict[str, list[dict]]:
    gt = json.loads((Path(work_dir) / "gt.json").read_text(encoding="utf-8"))
    return gt[split]


def gt_boxes(gt_split: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    return {img: np.array([it["bbox"] for it in items], dtype=np.float64).reshape(-1, 4) for img, items in gt_split.items()}


# ----------------------------------------------------------------------------
# 检测评测
# ----------------------------------------------------------------------------
def _match_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_thr: float,
    include: np.ndarray | None = None,
):
    """返回 (tp, fp, ignore) 三个布尔数组，与 pred 顺序对应。"""
    n = len(pred_boxes)
    tp = np.zeros(n, dtype=bool)
    fp = np.zeros(n, dtype=bool)
    ign = np.zeros(n, dtype=bool)
    if n == 0:
        return tp, fp, ign
    if include is None:
        include = np.ones(len(gt_boxes), dtype=bool)
    order = np.argsort(-pred_scores, kind="stable")
    matched = np.zeros(len(gt_boxes), dtype=bool)
    ious = np.zeros((n, len(gt_boxes)), dtype=np.float64)
    for k in range(n):
        if len(gt_boxes):
            ious[k] = bbox_iou(pred_boxes[k], gt_boxes)
    for k in order:
        best_j, best_iou = -1, -1.0
        for j in range(len(gt_boxes)):
            if include[j] and not matched[j] and ious[k, j] > best_iou:
                best_j, best_iou = j, ious[k, j]
        if best_j >= 0 and best_iou >= iou_thr:
            tp[k] = True
            matched[best_j] = True
        else:
            # 若与"未纳入本子集"的 GT 匹配，则忽略（不计 FP）
            if len(gt_boxes):
                excl = (~include) & (ious[k] >= iou_thr)
                if excl.any():
                    ign[k] = True
                else:
                    fp[k] = True
            else:
                fp[k] = True
    return tp, fp, ign


def _ap_from_arrays(scores: np.ndarray, tp: np.ndarray, fp: np.ndarray, ign: np.ndarray, n_gt: int) -> float:
    if n_gt <= 0:
        return float("nan")
    keep = ~ign
    s = scores[keep]
    t = tp[keep].astype(np.float64)
    f = fp[keep].astype(np.float64)
    if len(s) == 0:
        return 0.0
    order = np.argsort(-s, kind="stable")
    t, f = t[order], f[order]
    ctp = np.cumsum(t)
    cfp = np.cumsum(f)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    xs = np.linspace(0.0, 1.0, 101)
    ap = 0.0
    for x in xs:
        idx = np.where(mrec >= x)[0]
        ap += mpre[idx[0]] if len(idx) else 0.0
    return float(ap / 101.0)


def _collect(preds, gt_split, iou_thr, include_fn=None):
    gt_b = gt_boxes(gt_split)
    all_scores, all_tp, all_fp, all_ign = [], [], [], []
    n_gt = 0
    for img, items in gt_split.items():
        boxes = gt_b.get(img, np.zeros((0, 4)))
        if include_fn is not None:
            include = np.array([include_fn(it) for it in items], dtype=bool)
        else:
            include = np.ones(len(items), dtype=bool)
        n_gt += int(include.sum())
        plist = preds.get(img, [])
        if not plist:
            continue
        pb = np.array([p["bbox"] for p in plist], dtype=np.float64)
        ps = np.array([float(p["score"]) for p in plist], dtype=np.float64)
        tp, fp, ign = _match_image(pb, ps, boxes, iou_thr, include)
        all_scores.append(ps)
        all_tp.append(tp)
        all_fp.append(fp)
        all_ign.append(ign)
    if not all_scores:
        return np.zeros(0), np.zeros(0, bool), np.zeros(0, bool), np.zeros(0, bool), n_gt
    return (
        np.concatenate(all_scores),
        np.concatenate(all_tp),
        np.concatenate(all_fp),
        np.concatenate(all_ign),
        n_gt,
    )


def pr_f1_at_threshold(scores, tp, fp, ign, n_gt, thr: float):
    keep = (~ign) & (scores >= thr)
    t = int((tp & keep).sum())
    f = int((fp & keep).sum())
    fn = max(0, n_gt - t)
    p = t / max(t + f, 1e-9)
    r = t / max(n_gt, 1e-9)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return {"tp": t, "fp": f, "fn": fn, "precision": p, "recall": r, "f1": f1, "n_gt": n_gt}


def evaluate_detection(preds: dict, gt_split: dict, score_thr: float = 0.5, pr_points: int = 100) -> dict:
    """单类别检测评测（所有车牌合并为一类）。"""
    out: dict = {"score_thr": score_thr}
    # AP @ 各 IoU
    aps = {}
    cache = {}
    for thr in IOU_THRS:
        s, tp, fp, ign, n_gt = _collect(preds, gt_split, thr)
        cache[thr] = (s, tp, fp, ign, n_gt)
        aps[thr] = _ap_from_arrays(s, tp, fp, ign, n_gt)
    out["ap50"] = aps[0.5]
    out["ap75"] = aps[0.75]
    out["ap50_95"] = float(np.mean([aps[t] for t in IOU_THRS]))
    out["ap_by_iou"] = {str(k): v for k, v in aps.items()}
    s, tp, fp, ign, n_gt = cache[0.5]
    out["at_score_thr"] = pr_f1_at_threshold(s, tp, fp, ign, n_gt, score_thr)

    # PR 曲线（IoU=0.5）
    keep = ~ign
    order = np.argsort(-s[keep], kind="stable")
    k_s, k_tp, k_fp = s[keep][order], tp[keep][order].astype(float), fp[keep][order].astype(float)
    ctp, cfp = np.cumsum(k_tp), np.cumsum(k_fp)
    rec = ctp / max(n_gt, 1)
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    idx = np.linspace(0, len(rec) - 1, min(pr_points, max(1, len(rec)))).astype(int) if len(rec) else []
    out["pr_curve"] = {
        "recall": [float(rec[i]) for i in idx],
        "precision": [float(prec[i]) for i in idx],
        "scores": [float(k_s[i]) for i in idx],
    }

    # F1-置信度曲线
    f1_curve = {"conf": [], "precision": [], "recall": [], "f1": []}
    best = {"f1": -1.0, "conf": 0.5}
    for c in np.arange(0.05, 0.96, 0.05):
        m = pr_f1_at_threshold(s, tp, fp, ign, n_gt, float(c))
        f1_curve["conf"].append(float(c))
        f1_curve["precision"].append(m["precision"])
        f1_curve["recall"].append(m["recall"])
        f1_curve["f1"].append(m["f1"])
        if m["f1"] > best["f1"]:
            best = {"f1": m["f1"], "conf": float(c), **{k: m[k] for k in ("precision", "recall", "tp", "fp", "fn")}}
    out["f1_conf_curve"] = f1_curve
    out["best_f1"] = best

    # 尺寸分层（按 GT 框高度 px：<30 / 30-45 / >=45）
    size_defs = {"short(<30px)": lambda it: (it["bbox"][3] - it["bbox"][1]) < 30,
                 "mid(30-45px)": lambda it: 30 <= (it["bbox"][3] - it["bbox"][1]) < 45,
                 "tall(>=45px)": lambda it: (it["bbox"][3] - it["bbox"][1]) >= 45}
    out["by_size"] = {}
    for name, fn in size_defs.items():
        sub_ap = []
        for thr in (0.5, 0.75):
            ss, stp, sfp, sign, sngt = _collect(preds, gt_split, thr, include_fn=fn)
            sub_ap.append(_ap_from_arrays(ss, stp, sfp, sign, sngt))
        ss, stp, sfp, sign, sngt = _collect(preds, gt_split, 0.5, include_fn=fn)
        m = pr_f1_at_threshold(ss, stp, sfp, sign, sngt, score_thr)
        m.update({"ap50": sub_ap[0], "ap75": sub_ap[1], "n_gt": sngt})
        out["by_size"][name] = m

    # 类型分层（0 蓝 / 1 单层黄 / 2 双层黄 / 3 白）
    type_names = {0: "blue", 1: "yellow_single", 2: "yellow_double", 3: "white"}
    out["by_type"] = {}
    for t, name in type_names.items():
        fn = (lambda tt: (lambda it: it["type"] == tt))(t)
        ss, stp, sfp, sign, sngt = _collect(preds, gt_split, 0.5, include_fn=fn)
        m = pr_f1_at_threshold(ss, stp, sfp, sign, sngt, score_thr)
        m["ap50"] = _ap_from_arrays(ss, stp, sfp, sign, sngt) if sngt > 0 else float("nan")
        out["by_type"][name] = m

    # clean 子集（排除含"字"占位符/异常长度）
    fn_clean = lambda it: bool(it["clean"])  # noqa: E731
    ss, stp, sfp, sign, sngt = _collect(preds, gt_split, 0.5, include_fn=fn_clean)
    out["clean_subset"] = {"n_gt": sngt, "ap50": _ap_from_arrays(ss, stp, sfp, sign, sngt), **pr_f1_at_threshold(ss, stp, sfp, sign, sngt, score_thr)}
    return out


# ----------------------------------------------------------------------------
# 端到端评测（CRPD 官方口径：IoU>0.6 且文本完全一致）
# ----------------------------------------------------------------------------
def _norm_text(t: str) -> str:
    return "".join(ch for ch in str(t).upper() if ch.isalnum())


def evaluate_e2e(preds: dict, gt_split: dict, iou_thr: float = 0.6, use_accepted: bool = True, score_thr: float = 0.0) -> dict:
    tp = fp = fn = 0
    per_type = defaultdict(lambda: {"tp": 0, "n": 0})
    per_type_fp = Counter()
    clean_tp = clean_n = 0
    match_stats = Counter()
    for img, items in gt_split.items():
        gts = items
        gb = np.array([g["bbox"] for g in gts], dtype=np.float64).reshape(-1, 4)
        plist = preds.get(img, [])
        if use_accepted:
            plist = [p for p in plist if p.get("accepted", True)]
        plist = [p for p in plist if p.get("text") is not None and float(p.get("score", 1.0)) >= score_thr]
        plist = sorted(plist, key=lambda p: -float(p.get("score", 0.0)))
        matched = np.zeros(len(gts), dtype=bool)
        for p in plist:
            box = np.array(p["bbox"], dtype=np.float64)
            ious = bbox_iou(box, gb)
            ok = False
            if len(ious):
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr and not matched[j]:
                    matched[j] = True
                    ok = True
                    g = gts[j]
                    per_type[g["type"]]["n"] += 1
                    if _norm_text(p.get("text", "")) == _norm_text(g["text"]):
                        tp += 1
                        per_type[g["type"]]["tp"] += 1
                        match_stats["text_ok"] += 1
                        if g["clean"]:
                            clean_tp += 1
                    else:
                        fp += 1
                        per_type_fp[g["type"]] += 1
                        match_stats["text_wrong"] += 1
                    continue
            if not ok:
                fp += 1
                match_stats["unmatched_fp"] += 1
        for j, g in enumerate(gts):
            per_type[g["type"]]["n"] += 0
            if g["clean"]:
                clean_n += 1
            if not matched[j]:
                fn += 1
                per_type[g["type"]]["n"] += 1
    # per_type n 统计：需重算 GT 总数
    type_tot = Counter()
    for items in gt_split.values():
        for g in items:
            type_tot[g["type"]] += 1
    type_tp = Counter()
    for t, v in per_type.items():
        type_tp[t] = v["tp"]
    type_recall = {str(t): (type_tp[t] / type_tot[t] if type_tot[t] else float("nan")) for t in sorted(type_tot)}
    p = tp / max(tp + fp, 1e-9)
    r = tp / max(tp + fn, 1e-9)
    f = 2 * p * r / max(p + r, 1e-9)
    return {
        "iou_thr": iou_thr,
        "use_accepted": use_accepted,
        "score_thr": score_thr,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": p, "recall": r, "f1": f,
        "recall_by_type": type_recall,
        "type_counts": {str(k): v for k, v in sorted(type_tot.items())},
        "clean": {"tp": clean_tp, "n": clean_n, "recall": clean_tp / max(clean_n, 1e-9)},
        "match_stats": dict(match_stats),
    }


# ----------------------------------------------------------------------------
# 识别评测（oracle 裁剪）
# ----------------------------------------------------------------------------
def evaluate_recognition(records: list[dict], clean_only: bool = True, conf_edges=None) -> dict:
    """records: [{gt, raw, conf, accepted, text, type, clean}]"""
    rows = [r for r in records if (r["clean"] if clean_only else True)]
    n = len(rows)
    exact = sum(1 for r in rows if r["raw"] == r["gt"])
    cer = float(np.mean([levenshtein(r["raw"], r["gt"]) / max(1, len(r["gt"])) for r in rows])) if n else float("nan")
    accepted_rows = [r for r in rows if r["accepted"]]
    acc_correct = sum(1 for r in accepted_rows if r["text"] == r["gt"])
    per_type = {}
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        per_type[str(t)] = {
            "n": len(sub),
            "exact_raw": sum(1 for r in sub if r["raw"] == r["gt"]) / max(len(sub), 1),
            "cer": float(np.mean([levenshtein(r["raw"], r["gt"]) / max(1, len(r["gt"])) for r in sub])),
            "accepted": sum(1 for r in sub if r["accepted"]) / max(len(sub), 1),
            "accepted_acc": sum(1 for r in sub if r["accepted"] and r["text"] == r["gt"]) / max(1, sum(1 for r in sub if r["accepted"])),
        }
    by_len = {}
    for L in sorted({len(r["gt"]) for r in rows}):
        sub = [r for r in rows if len(r["gt"]) == L]
        by_len[str(L)] = {"n": len(sub), "exact_raw": sum(1 for r in sub if r["raw"] == r["gt"]) / max(len(sub), 1)}
    # 置信度分箱
    if conf_edges is None:
        conf_edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    bins = []
    for lo, hi in zip(conf_edges[:-1], conf_edges[1:]):
        sub = [r for r in rows if lo <= r["conf"] < hi]
        if not sub:
            continue
        bins.append({
            "lo": lo, "hi": hi, "n": len(sub),
            "exact": sum(1 for r in sub if r["raw"] == r["gt"]) / len(sub),
            "accepted": sum(1 for r in sub if r["accepted"]) / len(sub),
        })
    # 覆盖率-准确率曲线（按置信度阈值）
    cov = []
    for thr in np.arange(0.0, 1.0, 0.05):
        sub = [r for r in rows if r["conf"] >= thr]
        if not sub:
            continue
        cov.append({
            "thr": float(thr),
            "coverage": len(sub) / max(n, 1),
            "acc_on_covered": sum(1 for r in sub if r["raw"] == r["gt"]) / len(sub),
        })
    return {
        "clean_only": clean_only,
        "n": n,
        "exact_raw": exact / max(n, 1),
        "cer": cer,
        "accepted": len(accepted_rows) / max(n, 1),
        "accepted_acc": acc_correct / max(len(accepted_rows), 1),
        "coverage_exact": acc_correct / max(n, 1),
        "per_type": per_type,
        "by_len": by_len,
        "conf_bins": bins,
        "coverage_curve": cov,
    }


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", default=str(Path(__file__).resolve().parents[1] / "work" / "crpd_double"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--score-thr", type=float, default=0.5)
    args = ap.parse_args()
    preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
    gt = load_gt(args.gt, args.split)
    res = evaluate_detection(preds["images"] if "images" in preds else preds, gt, score_thr=args.score_thr)
    print(json.dumps({k: v for k, v in res.items() if k not in ("pr_curve", "f1_conf_curve")}, ensure_ascii=False, indent=2))
