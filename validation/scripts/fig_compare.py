#!/usr/bin/env python3
"""根据 results/summary.json 生成检测 / 端到端 / 识别的对比图。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti SC", "Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def rpath(name: str) -> Path:
    """优先读取 results/ 下的新结果；否则读取随仓库分发的 results/raw/ 原始输出。"""
    p = RES / name
    return p if p.exists() else RES / "raw" / name
FIGS = ROOT / "figures"

SHORT = {
    "demo": "cn-alpr 演示\n(zero-shot)",
    "classical": "传统 CV",
    "fastalpr": "FastALPR\n(zero-shot)",
    "hyperlpr3": "HyperLPR3\n(zero-shot)",
    "yolov8n": "YOLOv8n\n微调",
    "yolo11n": "YOLO11n\n微调",
    "yolo26n": "YOLO26n\n微调",
}
SHORT_ONE = {
    "demo": "cn-alpr 演示 (zero-shot)",
    "classical": "传统 CV",
    "fastalpr": "FastALPR (zero-shot)",
    "hyperlpr3": "HyperLPR3 (zero-shot)",
    "yolov8n": "YOLOv8n 微调",
    "yolo11n": "YOLO11n 微调",
    "yolo26n": "YOLO26n 微调",
}
COLORS = {
    "demo": "#9e9e9e",
    "classical": "#8d6e63",
    "fastalpr": "#ff9800",
    "hyperlpr3": "#7e57c2",
    "yolov8n": "#1e88e5",
    "yolo11n": "#43a047",
    "yolo26n": "#e53935",
}
REC_SHORT = {
    "demo": "cn-alpr 演示\n(zero-shot)",
    "lprnet32": "LPRNet-CN\n32×128 微调",
    "lprnet48": "LPRNet-CN\n48×160 微调",
    "clearlpr_ccpd": "ClearLPR\n(CCPD)",
    "clearlpr_cblprd": "ClearLPR\n(CCPD+CBLPRD)",
}
REC_COLORS = {
    "demo": "#9e9e9e",
    "lprnet32": "#42a5f5",
    "lprnet48": "#1e88e5",
    "clearlpr_ccpd": "#ffb74d",
    "clearlpr_cblprd": "#ef6c00",
}
E2E_SHORT = {
    "hyperlpr3": "HyperLPR3",
    "fastalpr": "FastALPR",
    "demo": "cn-alpr 演示",
    "finetuned": "cn-alpr 微调\n(YOLO26n+LPRNet32)",
    "hybrid": "YOLO26n +\nClearLPR",
}


def load_summary() -> dict:
    return json.loads((RES / "summary.json").read_text(encoding="utf-8"))


def _order(keys, preferred):
    return [k for k in preferred if k in keys]


def pr_curves(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    for k in keys:
        c = det[k]["pr_curve"]
        rec = np.array(c["recall"]); prec = np.array(c["precision"])
        # 精度包络（从右向左取最大）
        env = prec.copy()
        for i in range(len(env) - 2, -1, -1):
            env[i] = max(env[i], env[i + 1])
        mrec = np.concatenate([[0.0], rec, [1.0]])
        mpre = np.concatenate([[env[0] if len(env) else 0.0], env, [0.0]])
        ax.plot(mrec, mpre, label=f"{SHORT_ONE[k]}  AP50={det[k]['ap50']:.3f}", color=COLORS.get(k), linewidth=2.0)
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title("CRPD_double 测试集：各检测方法 PR 曲线（IoU=0.5）")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.03)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS / "04_pr_curves.png", dpi=150)
    plt.close(fig)


def det_metrics_bar(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    w = 0.38
    ap50 = [det[k]["ap50"] for k in keys]
    ap5095 = [det[k]["ap50_95"] for k in keys]
    b1 = ax.bar(x - w / 2, ap50, w, label="mAP@0.5", color="#1e88e5")
    b2 = ax.bar(x + w / 2, ap5095, w, label="mAP@0.5:0.95", color="#90caf9")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [SHORT[k] for k in keys], fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("AP")
    ax.set_title("(a) 检测精度：mAP@0.5 与 mAP@0.5:0.95")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    ax = axes[1]
    w = 0.26
    for i, (name, col) in enumerate([("precision", "#43a047"), ("recall", "#fb8c00"), ("f1", "#e53935")]):
        vals = [det[k]["at_val_thr"][name] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w, label={"precision": "Precision", "recall": "Recall", "f1": "F1"}[name], color=col)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, [SHORT[k] for k in keys], fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("指标值")
    ax.set_title("(b) val 选定阈值下的 P / R / F1（IoU=0.5）")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("CRPD_double 测试集：检测方法横向对比（n=1102 图 / 2204 牌）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGS / "05_det_metrics_bar.png", dpi=150)
    plt.close(fig)


def f1_conf_curves(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for k in keys:
        c = det[k]["f1_conf_curve"]
        ax.plot(c["conf"], c["f1"], marker="o", markersize=3, label=SHORT_ONE[k], color=COLORS.get(k), linewidth=1.8)
        best = det[k]["best_f1"]
        ax.scatter([best["conf"]], [best["f1"]], color=COLORS.get(k), s=45, zorder=5, edgecolor="white")
    ax.set_xlabel("检测置信度阈值")
    ax.set_ylabel("F1（IoU=0.5）")
    ax.set_title("F1–置信度曲线（圆点为各方法最佳 F1）")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, loc="lower center")
    fig.tight_layout()
    fig.savefig(FIGS / "06_f1_conf_curves.png", dpi=150)
    plt.close(fig)


def size_breakdown(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    sizes = ["short(<30px)", "mid(30-45px)", "tall(>=45px)"]
    size_names = ["短 <30px", "中 30–45px", "高 ≥45px"]
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for ax, metric, title in [(axes[0], "ap50", "(a) 按目标高度的 AP@0.5"), (axes[1], "recall", "(b) 按目标高度的 Recall（val 阈值）")]:
        w = 0.26
        for i, (s, sn) in enumerate(zip(sizes, size_names)):
            vals = [det[k]["by_size"][s][metric] for k in keys]
            bars = ax.bar(x + (i - 1) * w, vals, w, label=sn)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7)
        n_gt = [det[keys[0]]["by_size"][s]["n_gt"] for s in sizes]
        ax.set_xticks(x, [SHORT[k] for k in keys], fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_title(title + f"（GT 数量：{n_gt[0]}/{n_gt[1]}/{n_gt[2]}）")
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    fig.suptitle("CRPD_double 测试集：按车牌尺寸分层对比", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "07_size_breakdown.png", dpi=150)
    plt.close(fig)


def type_recall(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    types = ["blue", "yellow_single", "yellow_double", "white"]
    tnames = ["蓝牌(2025)", "单层黄牌(165)", "双层黄牌(12)", "白牌(2)"]
    x = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(12, 5.6))
    w = 0.2
    for i, (t, tn) in enumerate(zip(types, tnames)):
        vals = [det[k]["by_type"][t]["recall"] for k in keys]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=tn)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, [SHORT[k] for k in keys], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall（IoU=0.5，val 阈值）")
    ax.set_title("CRPD_double 测试集：按车牌类型分层的召回率（括号内为 GT 数）")
    ax.legend(fontsize=8, ncol=4, loc="upper center")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(FIGS / "08_type_recall.png", dpi=150)
    plt.close(fig)


def acc_latency(summary: dict) -> None:
    det = summary["detection"]
    keys = _order(det.keys(), ["demo", "classical", "fastalpr", "hyperlpr3", "yolov8n", "yolo11n", "yolo26n"])
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, metric, ylabel in [(axes[0], "ap50", "AP@0.5"), (axes[1], "f1", "F1（val 阈值）")]:
        for k in keys:
            ms = det[k]["timing_ms"].get("mean_ms", 0.0)
            y = det[k]["ap50"] if metric == "ap50" else det[k]["at_val_thr"]["f1"]
            ax.scatter([ms], [y], s=180, color=COLORS.get(k), edgecolor="white", zorder=4)
            ax.annotate(SHORT_ONE[k], (ms, y), textcoords="offset points", xytext=(8, 6), fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("单图平均延迟（ms，CPU，log 轴）")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3, linestyle="--")
        ax.set_xlim(1.5, 120)
    axes[0].set_title("(a) 精度 vs 延迟（AP@0.5）")
    axes[1].set_title("(b) 精度 vs 延迟（F1）")
    fig.suptitle("CRPD_double：精度–延迟权衡（同机 M4 Max，ONNX/CPU）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "09_acc_latency.png", dpi=150)
    plt.close(fig)


def e2e_bar(summary: dict) -> None:
    e2e = summary["e2e"]
    keys = _order(e2e.keys(), ["hyperlpr3", "fastalpr", "demo", "finetuned", "hybrid"])
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, field, title in [(axes[0], "accepted", "(a) 应用拒识/接受后的结果"), (axes[1], "raw", "(b) 原始输出（不拒识）")]:
        w = 0.26
        for i, (m, col, lab) in enumerate([("precision", "#43a047", "Precision"), ("recall", "#fb8c00", "Recall"), ("f1", "#e53935", "F1")]):
            vals = [e2e[k][field][m] for k in keys]
            bars = ax.bar(x + (i - 1) * w, vals, w, color=col, label=lab)
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", fontsize=7)
        ax.set_xticks(x, [E2E_SHORT.get(k, k) for k in keys], fontsize=8.5)
        ax.set_ylim(0, 1.32)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.legend(fontsize=8, loc="upper right", ncol=3)
    fig.suptitle("端到端评测（CRPD 口径：IoU>0.6 且文本完全一致，测试集 2204 牌）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "11_e2e_bar.png", dpi=150)
    plt.close(fig)


def rec_compare(summary: dict) -> None:
    rec = summary["recognition"]
    keys = _order(rec.keys(), ["demo", "lprnet32", "lprnet48", "clearlpr_ccpd", "clearlpr_cblprd"])
    x = np.arange(len(keys))
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axes[0]
    w = 0.38
    exact = [rec[k]["exact_raw"] for k in keys]
    cer = [rec[k]["cer"] for k in keys]
    b1 = ax.bar(x - w / 2, exact, w, label="整牌准确率 (Exact Match)", color="#1e88e5")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, cer, w, label="字符错误率 (CER)", color="#ffb300", alpha=0.85)
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", fontsize=8)
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, f"{b.get_height():.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, [REC_SHORT[k] for k in keys], fontsize=8)
    ax.set_ylim(0, 1.12); ax2.set_ylim(0, 0.45)
    ax.set_ylabel("整牌准确率"); ax2.set_ylabel("CER")
    ax.set_title("(a) Oracle 裁剪识别：准确率与 CER")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    ax = axes[1]
    types = ["0", "1", "2", "3"]
    tnames = ["蓝牌", "单层黄牌", "双层黄牌", "白牌"]
    w = 0.16
    for i, k in enumerate(keys):
        vals = [rec[k]["per_type"].get(t, {}).get("exact_raw", 0.0) for t in types]
        bars = ax.bar(np.arange(len(types)) + (i - (len(keys) - 1) / 2) * w, vals, w, label=REC_SHORT[k].replace("\n", " "), color=REC_COLORS.get(k))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{v:.2f}", ha="center", fontsize=5.5, rotation=90)
    ax.set_xticks(np.arange(len(types)), [f"{n}\n(n={rec[keys[0]]['per_type'].get(t,{}).get('n','?')})" for t, n in zip(types, tnames)], fontsize=8.5)
    ax.set_ylim(0, 1.18)
    ax.set_title("(b) 按车牌类型的整牌准确率")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("CRPD_double 测试集：识别器横向对比（GT 框 oracle 裁剪，n=2188 clean）", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "12_rec_compare.png", dpi=150)
    plt.close(fig)


def rec_curves(summary: dict) -> None:
    rec = summary["recognition"]
    keys = _order(rec.keys(), ["demo", "lprnet32", "lprnet48", "clearlpr_ccpd", "clearlpr_cblprd"])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    for k in keys:
        c = rec[k]["coverage_curve"]
        thr = [p["thr"] for p in c]; cov = [p["coverage"] for p in c]; acc = [p["acc_on_covered"] for p in c]
        ax.plot(cov, acc, marker="o", markersize=3, label=SHORT_ONE.get(k, REC_SHORT[k].replace("\n", " ")), color=REC_COLORS.get(k), linewidth=1.8)
    ax.set_xlabel("覆盖率 Coverage（置信度 ≥ 阈值的样本占比）")
    ax.set_ylabel("覆盖样本上的整牌准确率")
    ax.set_title("(a) 覆盖率–准确率曲线（oracle 裁剪）")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, loc="lower left")
    ax = axes[1]
    keys2 = [k for k in keys if k in ("lprnet48", "clearlpr_cblprd", "lprnet32")]
    all_bins = {}
    for k in keys2:
        for b in rec[k]["conf_bins"]:
            all_bins[(b["lo"], b["hi"])] = b
    bin_keys = sorted(all_bins.keys())
    labels = [f"{lo:.2f}-{min(hi, 1.0):.2f}" for lo, hi in bin_keys]
    x = np.arange(len(labels))
    w = 0.8 / max(1, len(keys2))
    for i, k in enumerate(keys2):
        lookup = {(b["lo"], b["hi"]): b for b in rec[k]["conf_bins"]}
        vals = [lookup.get(bk, {}).get("exact", 0.0) for bk in bin_keys]
        ns = [lookup.get(bk, {}).get("n", 0) for bk in bin_keys]
        bars = ax.bar(x + (i - (len(keys2) - 1) / 2) * w, vals, w, label=REC_SHORT[k].replace("\n", " "), color=REC_COLORS.get(k))
        for b, n in zip(bars, ns):
            if n:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, str(n), ha="center", fontsize=6)
    ax.set_xticks(x, labels, fontsize=8, rotation=20)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("模型置信度区间（柱顶数字为样本数）")
    ax.set_ylabel("整牌准确率")
    ax.set_title("(b) 置信度分箱校准（准确率）")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("识别置信度分析", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "13_rec_confidence.png", dpi=150)
    plt.close(fig)


def error_breakdown(summary: dict) -> None:
    """对微调管线做失败归因（基于测试集预测文件）。"""
    pred_path = rpath("finetuned_test_preds.json")
    if not pred_path.exists():
        return
    if not (ROOT / "work" / "crpd_double" / "gt.json").exists():
        print("[skip] error_breakdown 需要 work/crpd_double/gt.json（先运行 scripts/crpd_prepare.py 生成）")
        return
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import metrics as M

    gt = M.load_gt(ROOT / "work" / "crpd_double", "test")
    preds = json.loads(pred_path.read_text(encoding="utf-8"))["images"]
    thr = summary["e2e"].get("finetuned", {}).get("val_thr", 0.25)
    cats = {"correct": 0, "text_wrong": 0, "rejected": 0, "missed": 0, "wrong_box": 0}
    size_missed = {"short": 0, "mid": 0, "tall": 0}
    size_total = {"short": 0, "mid": 0, "tall": 0}
    for img, items in gt.items():
        plist = [p for p in preds.get(img, []) if p["score"] >= thr]
        acc_plist = [p for p in plist if p.get("accepted")]
        gb = np.array([it["bbox"] for it in items])
        matched = np.zeros(len(items), bool)
        used = set()
        # 先匹配 accepted 且文本正确的
        for i, p in enumerate(sorted(acc_plist, key=lambda x: -x["score"])):
            ious = M.bbox_iou(np.array(p["bbox"]), gb)
            j = int(np.argmax(ious)) if len(ious) else -1
            if j >= 0 and ious[j] >= 0.6 and not matched[j]:
                matched[j] = True
                if M._norm_text(p.get("text", "")) == M._norm_text(items[j]["text"]):
                    cats["correct"] += 1
                else:
                    cats["text_wrong"] += 1
        # 再看不接受的（匹配到框但被拒识）
        rej = [p for p in plist if not p.get("accepted")]
        for p in sorted(rej, key=lambda x: -x["score"]):
            ious = M.bbox_iou(np.array(p["bbox"]), gb)
            j = int(np.argmax(ious)) if len(ious) else -1
            if j >= 0 and ious[j] >= 0.6 and not matched[j]:
                matched[j] = True
                cats["rejected"] += 1
        for j, it in enumerate(items):
            if matched[j]:
                continue
            h = it["bbox"][3] - it["bbox"][1]
            b = "short" if h < 30 else "mid" if h < 45 else "tall"
            size_total[b] += 1
            # 是否有框匹配但未被计入（IoU 0.3-0.6 视为定位偏差）
            best = 0.0
            for p in plist:
                ious = M.bbox_iou(np.array(p["bbox"]), gb[j:j + 1])
                best = max(best, float(ious[0]) if len(ious) else 0.0)
            if best >= 0.3:
                cats["wrong_box"] += 1
            else:
                cats["missed"] += 1
                size_missed[b] += 1
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = {"correct": "正确", "text_wrong": "识别文本错误", "rejected": "被规则拒识", "wrong_box": "框定位偏差(0.3≤IoU<0.6)", "missed": "漏检(无框 IoU≥0.3)"}
    order = ["correct", "text_wrong", "rejected", "wrong_box", "missed"]
    colors = ["#43a047", "#fb8c00", "#ab47bc", "#8d6e63", "#e53935"]
    vals = [cats[k] for k in order]
    bars = axes[0].bar([names[k] for k in order], vals, color=colors)
    total = sum(vals)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + total * 0.008, f"{int(b.get_height())}\n({b.get_height()/total:.1%})", ha="center", fontsize=8)
    axes[0].set_title(f"(a) 端到端失败归因（GT 牌 n={total}，阈值 {thr:.2f}）")
    axes[0].set_ylabel("车牌数")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].set_ylim(0, max(vals) * 1.25)
    axes[0].grid(axis="y", alpha=0.3, linestyle="--")
    x = np.arange(3)
    recall = [1 - size_missed[k] / max(1, size_total[k]) for k in ("short", "mid", "tall")]
    bars = axes[1].bar(["短 <30px", "中 30–45px", "高 ≥45px"], recall, color=["#e53935", "#fb8c00", "#43a047"])
    for b, k in zip(bars, ("short", "mid", "tall")):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.3f}\n({size_total[k]-size_missed[k]}/{size_total[k]})", ha="center", fontsize=8)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("(b) 按尺寸的端到端召回率（含识别正确）")
    axes[1].grid(axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("微调管线（YOLO26n + LPRNet32）错误分析", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(FIGS / "14_error_analysis.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    pr_curves(summary)
    det_metrics_bar(summary)
    f1_conf_curves(summary)
    size_breakdown(summary)
    type_recall(summary)
    acc_latency(summary)
    e2e_bar(summary)
    rec_compare(summary)
    rec_curves(summary)
    error_breakdown(summary)
    print("figures saved to", FIGS)


if __name__ == "__main__":
    main()
