#!/usr/bin/env python3
"""省份覆盖与识别错误分析图。"""
from __future__ import annotations

import csv
import json
from collections import Counter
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
WORK = ROOT / "work" / "crpd_double"

REC_FILES = {
    "demo": ("cn-alpr 演示\n(zero-shot)", "demo_test_rec.json", "#9e9e9e"),
    "lprnet32": ("LPRNet-CN 微调\n(32×128)", "lprnet_crpd_test_rec.json", "#1e88e5"),
    "lprnet48": ("LPRNet-CN 微调\n(48×160)", "lprnet_crpd48_test_rec.json", "#64b5f6"),
    "clearlpr_ccpd": ("ClearLPR\n(CCPD)", "clearlpr_ccpd_test_rec.json", "#ffb74d"),
    "clearlpr_cblprd": ("ClearLPR\n(CCPD+CBLPRD)", "clearlpr_cblprd_test_rec.json", "#ef6c00"),
}


def main() -> None:
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if r["clean"] == "1"]
    train_c = Counter(r["text"][0] for r in rows if r["split"] == "train")
    test_c = Counter(r["text"][0] for r in rows if r["split"] == "test")
    provs = ["川", "云", "桂", "渝", "宁", "赣", "沪", "粤", "苏", "浙", "京", "新", "鄂"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.2, 1.1, 1.0]})

    # (a) 省份分布 train vs test
    ax = axes[0]
    x = np.arange(len(provs))
    w = 0.38
    tr = [train_c.get(p, 0) for p in provs]
    te = [test_c.get(p, 0) for p in provs]
    b1 = ax.bar(x - w / 2, [max(v, 0.5) for v in tr], w, label="训练集", color="#1e88e5")
    b2 = ax.bar(x + w / 2, [max(v, 0.5) for v in te], w, label="测试集", color="#e53935")
    for b, v in zip(b1, tr):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12, str(v), ha="center", fontsize=7, rotation=90)
    for b, v in zip(b2, te):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.12, str(v), ha="center", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x, provs)
    ax.set_ylim(0.4, max(max(tr), max(te)) * 4)
    ax.set_title("(a) 省份简称分布：训练集 vs 测试集（对数坐标）")
    ax.set_ylabel("车牌数（log）")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (b) 川 vs 非川准确率
    ax = axes[1]
    names, seen_acc, unseen_acc, colors = [], [], [], []
    for k, (label, fname, col) in REC_FILES.items():
        recs = [r for r in json.loads((rpath(fname)).read_text(encoding="utf-8"))["records"] if r["clean"]]
        s = [r for r in recs if r["gt"][0] == "川"]
        u = [r for r in recs if r["gt"][0] != "川"]
        names.append(label)
        seen_acc.append(sum(1 for r in s if r["raw"] == r["gt"]) / max(1, len(s)))
        unseen_acc.append(sum(1 for r in u if r["raw"] == r["gt"]) / max(1, len(u)))
        colors.append(col)
    x = np.arange(len(names))
    w = 0.38
    b1 = ax.bar(x - w / 2, seen_acc, w, label="川牌（训练集充分出现，n=1125）", color="#1e88e5")
    b2 = ax.bar(x + w / 2, unseen_acc, w, label="非川牌（训练集未见/极少，n=1063）", color="#e53935")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}", ha="center", fontsize=7)
    ax.set_xticks(x, names, fontsize=7.5)
    ax.set_ylim(0, 1.15)
    ax.set_title("(b) 识别准确率：川牌 vs 非川牌")
    ax.set_ylabel("整牌准确率")
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # (c) 省份混淆 Top10（LPRNet32 微调）
    ax = axes[2]
    recs = [r for r in json.loads((rpath("lprnet_crpd_test_rec.json")).read_text(encoding="utf-8"))["records"] if r["clean"]]
    conf = Counter((r["gt"][0], r["raw"][0]) for r in recs if len(r["raw"]) == len(r["gt"]) and r["raw"][0] != r["gt"][0])
    top = conf.most_common(10)[::-1]
    ax.barh([f"{a} → {b}" for (a, b), _ in top], [n for _, n in top], color="#8e24aa")
    for i, (_, n) in enumerate(top):
        ax.text(n + 1, i, str(n), va="center", fontsize=8)
    ax.set_title("(c) LPRNet-CN(微调) 省份混淆 Top10")
    ax.set_xlabel("车牌数")
    ax.grid(axis="x", alpha=0.3, linestyle="--")

    fig.suptitle("CRPD_double：省份覆盖不足是识别错误的主因", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIGS / "15_province_analysis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
