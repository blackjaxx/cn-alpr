#!/usr/bin/env python3
"""补充实验图：同分布对照、CRPD_single 跨数据集、置信区间与多种子、裁剪外扩消融。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "figs"
for fp in ["/System/Library/Fonts/STHeiti Medium.ttc", "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]:
    if Path(fp).exists():
        font_manager.fontManager.addfont(fp)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#9D755D", "#BAB0AC"]


def load(name: str):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fig_indist(summary: dict):
    ind = load("summary_indist.json")
    if ind is None:
        print("[skip] fig 18: summary_indist.json missing")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    # A: recognition oracle
    ax = axes[0]
    labels = ["LPRNet32\n(全量 train 7664)", "LPRNet-indist\n(fit 5374)"]
    test = [summary["recognition"]["lprnet32"]["exact_raw"], ind["recognition"]["lprnet_indist_on_test"]["exact_raw"]]
    test_in = [ind["recognition"]["lprnet32_full_on_test_in"]["exact_raw"], ind["recognition"]["lprnet_indist_on_test_in"]["exact_raw"]]
    x = np.arange(2)
    ax.bar(x - 0.18, test, 0.36, label="跨省 test (官方)", color=COLORS[3])
    ax.bar(x + 0.18, test_in, 0.36, label="同分布 test_in (留出)", color=COLORS[0])
    for i in range(2):
        ax.text(x[i] - 0.18, test[i] + 0.01, f"{test[i]*100:.1f}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, test_in[i] + 0.01, f"{test_in[i]*100:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("oracle 整牌准确率 (clean)")
    ax.set_title("(a) 识别：同分布 vs 跨省", fontsize=11)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # B: E2E F1
    ax = axes[1]
    vals = [summary["e2e"]["finetuned"]["accepted"]["f1"], ind["e2e"]["finetuned"]["f1"]]
    bars = ax.bar(["跨省 test\n(官方划分)", "同分布 test_in\n(留出)"], vals, color=[COLORS[3], COLORS[0]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.08); ax.set_ylabel("端到端 F1 (IoU>0.6 且文本全对)")
    ax.set_title("(b) 端到端：同分布 vs 跨省\n(cn-alpr 微调管线)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)

    # C: detection AP50
    ax = axes[2]
    vals = [summary["detection"]["yolo26n"]["ap50"], ind["detection"]["yolo26n"]["ap50"]]
    bars = ax.bar(["跨省 test", "同分布 test_in"], vals, color=[COLORS[3], COLORS[0]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0.9, 1.02); ax.set_ylabel("检测 AP50")
    ax.set_title("(c) 检测：同分布 vs 跨省\n(YOLO26n 微调)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("图 18：同分布对照——同一套方法在「留出同省 test_in」与「跨省官方 test」上的表现", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "18_indist_control.png", dpi=160)
    plt.close(fig)
    print("saved 18_indist_control.png")


def fig_single(summary: dict):
    s = load("summary_single.json")
    if s is None:
        print("[skip] fig 19: summary_single.json missing")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    provs = ["桂", "云", "川"]
    lp = [s["recognition"]["lprnet32"]["by_province"][p]["exact"] for p in provs]
    cl = [s["recognition"]["clearlpr_cblprd"]["by_province"][p]["exact"] for p in provs]
    x = np.arange(3)
    ax.bar(x - 0.18, lp, 0.36, label="LPRNet-CN 微调（CRPD_double train）", color=COLORS[3])
    ax.bar(x + 0.18, cl, 0.36, label="ClearLPR（CCPD+CBLPRD）", color=COLORS[0])
    for i in range(3):
        ax.text(x[i] - 0.18, lp[i] + 0.015, f"{lp[i]*100:.1f}%", ha="center", fontsize=9)
        ax.text(x[i] + 0.18, cl[i] + 0.015, f"{cl[i]*100:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"{p}牌 (n={s['recognition']['lprnet32']['by_province'][p]['n']})" for p in provs])
    ax.set_ylim(0, 1.1); ax.set_ylabel("oracle 整牌准确率 (clean)")
    ax.set_title("(a) CRPD_single test 分省识别准确率", fontsize=11)
    ax.legend(fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    keys = [("hyperlpr3", "HyperLPR3"), ("hybrid", "YOLO26n+ClearLPR"), ("finetuned", "cn-alpr 微调\n(YOLO26n+LPRNet32)")]
    vals = [s["e2e"][k]["f1"] for k, _ in keys]
    bars = ax.bar([n for _, n in keys], vals, color=[COLORS[1], COLORS[0], COLORS[3]], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.08); ax.set_ylabel("端到端 F1")
    ax.set_title(f"(b) CRPD_single test 端到端 F1\n(检测 AP50={s['detection']['yolo26n']['ap50']:.3f}，跨数据集零样本)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle("图 19：跨数据集评测——在 CRPD_double 上训练的模型直接用于 CRPD_single test（1070 图/牌）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGS / "19_crpd_single.png", dpi=160)
    plt.close(fig)
    print("saved 19_crpd_single.png")


def fig_ci(summary: dict):
    boot = load("bootstrap_ci.json")
    if boot is None:
        print("[skip] fig 20: bootstrap_ci.json missing")
        return
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8))
    # detection AP50
    ax = axes[0]
    keys = ["yolo26n", "hyperlpr3", "fastalpr", "classical", "demo"]
    names = ["YOLO26n 微调", "HyperLPR3", "FastALPR", "传统 CV", "演示权重"]
    pts = [boot["methods"][k]["detection"]["ap50"]["point"] for k in keys]
    lo = [boot["methods"][k]["detection"]["ap50"]["point"] - boot["methods"][k]["detection"]["ap50"]["lo"] for k in keys]
    hi = [boot["methods"][k]["detection"]["ap50"]["hi"] - boot["methods"][k]["detection"]["ap50"]["point"] for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, pts, color=COLORS[0], xerr=[lo, hi], capsize=3, height=0.55)
    for yi, p, h in zip(y, pts, hi):
        ax.text(p + h + 0.015, yi, f"{p:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.set_xlim(0, 1.14)
    ax.set_xlabel("AP50 (95% CI)"); ax.set_title("(a) 检测 AP50 及 bootstrap 95% CI", fontsize=11); ax.grid(axis="x", alpha=0.3)

    # E2E F1
    ax = axes[1]
    keys = ["hybrid", "hyperlpr3", "finetuned", "demo"]
    names = ["YOLO26n\n+ClearLPR", "HyperLPR3", "cn-alpr 微调", "演示权重"]
    pts = [boot["methods"][k]["e2e"]["f1"]["point"] for k in keys]
    lo = [boot["methods"][k]["e2e"]["f1"]["point"] - boot["methods"][k]["e2e"]["f1"]["lo"] for k in keys]
    hi = [boot["methods"][k]["e2e"]["f1"]["hi"] - boot["methods"][k]["e2e"]["f1"]["point"] for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, pts, color=COLORS[2], xerr=[lo, hi], capsize=3, height=0.55)
    for yi, p, h in zip(y, pts, hi):
        ax.text(p + h + 0.015, yi, f"{p:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.set_xlim(0, 1.14)
    ax.set_xlabel("端到端 F1 (95% CI)"); ax.set_title("(b) 端到端 F1 及 95% CI", fontsize=11); ax.grid(axis="x", alpha=0.3)

    # recognition acc + seeds
    ax = axes[2]
    keys = ["clearlpr_cblprd", "clearlpr_ccpd", "lprnet32", "lprnet48", "demo"]
    names = ["ClearLPR\n(CCPD+CBLPRD)", "ClearLPR\n(CCPD)", "LPRNet32", "LPRNet48", "演示识别"]
    pts = [boot["methods"][k]["recognition"]["exact_raw"]["point"] for k in keys]
    lo = [boot["methods"][k]["recognition"]["exact_raw"]["point"] - boot["methods"][k]["recognition"]["exact_raw"]["lo"] for k in keys]
    hi = [boot["methods"][k]["recognition"]["exact_raw"]["hi"] - boot["methods"][k]["recognition"]["exact_raw"]["point"] for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.barh(y, pts, color=COLORS[1], xerr=[lo, hi], capsize=3, height=0.55)
    for yi, p, h in zip(y, pts, hi):
        ax.text(p + h + 0.015, yi, f"{p:.3f}", va="center", fontsize=9)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5); ax.set_xlim(0, 1.14)
    ax.set_xlabel("oracle 整牌准确率 (95% CI)"); ax.set_title("(c) 识别准确率及 95% CI", fontsize=11); ax.grid(axis="x", alpha=0.3)
    fig.suptitle("图 20：关键指标的图像级 bootstrap 95% 置信区间（B=1000，test n=1102 图 / 2188 牌）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.6)
    fig.savefig(FIGS / "20_bootstrap_ci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved 20_bootstrap_ci.png")


def fig_margin():
    m = load("ablation_margin.json")
    if m is None:
        print("[skip] fig 21: ablation_margin.json missing")
        return
    xs = sorted(float(k) for k in m)
    overall = [m[str(x)]["exact_raw"] for x in xs]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot([x * 100 for x in xs], [v * 100 for v in overall], "o-", color=COLORS[0], lw=2, label="clean 总体")
    for t, name, c in [("0", "蓝牌", COLORS[1]), ("1", "单层黄牌", COLORS[2]), ("2", "双层黄牌", COLORS[3])]:
        ys = [m[str(x)]["per_type"].get(t, {}).get("exact_raw", np.nan) * 100 for x in xs]
        ax.plot([x * 100 for x in xs], ys, "s--", color=c, lw=1.3, ms=4, label=name)
    for x, v in zip(xs, overall):
        ax.text(x * 100, v * 100 + 1.2, f"{v*100:.1f}", ha="center", fontsize=9)
    ax.axvline(4, color="gray", ls=":", lw=1)
    ax.set_xlabel("识别裁剪框外扩比例 margin (%)")
    ax.set_ylabel("oracle 整牌准确率 (%)")
    ax.set_title("图 21：裁剪外扩比例消融（LPRNet-CN 32×128，CRPD_double test clean n=2188）", fontsize=11)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGS / "21_margin_ablation.png", dpi=160)
    plt.close(fig)
    print("saved 21_margin_ablation.png")


def main() -> int:
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    fig_indist(summary)
    fig_single(summary)
    fig_ci(summary)
    fig_margin()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
