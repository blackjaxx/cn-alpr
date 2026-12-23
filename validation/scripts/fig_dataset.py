#!/usr/bin/env python3
"""数据集概览与样本网格图。"""
from __future__ import annotations

import os

import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Heiti SC", "Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "crpd_double"
FIGS = ROOT / "figures"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))

TYPE_NAMES = {0: "蓝牌(0)", 1: "单层黄牌(1)", 2: "双层黄牌(2)", 3: "白牌(3)"}
TYPE_COLORS = {0: "#2b6cb0", 1: "#d69e2e", 2: "#b7791f", 3: "#718096"}


def dataset_overview() -> None:
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))
    stats = json.loads((WORK / "stats.json").read_text(encoding="utf-8"))
    splits = ["train", "val", "test"]
    labels = {"train": "训练集 train", "val": "验证集 val", "test": "测试集 test"}

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    # (a) 图像/车牌数
    ax = axes[0, 0]
    imgs = [stats["splits"][s]["images"] for s in splits]
    plates = [stats["splits"][s]["plates"] for s in splits]
    x = np.arange(3)
    b1 = ax.bar(x - 0.2, imgs, 0.4, label="图像数", color="#4c78a8")
    b2 = ax.bar(x + 0.2, plates, 0.4, label="车牌框数", color="#f58518")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 60, f"{int(b.get_height())}", ha="center", fontsize=9)
    ax.set_xticks(x, [labels[s] for s in splits])
    ax.set_title("(a) 划分规模：图像数与车牌框数")
    ax.set_ylabel("数量")
    ax.legend()
    ax.set_ylim(0, max(plates) * 1.18)

    # (b) 类型分布
    ax = axes[0, 1]
    width = 0.2
    for i, t in enumerate([0, 1, 2, 3]):
        vals = [stats["splits"][s]["types"].get(str(t), 0) for s in splits]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=TYPE_NAMES[t], color=TYPE_COLORS[t])
        for b, v in zip(bars, vals):
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.15, str(v), ha="center", fontsize=7, rotation=90)
    ax.set_yscale("log")
    ax.set_xticks(x, [labels[s] for s in splits])
    ax.set_title("(b) 车牌类型分布（对数坐标）")
    ax.set_ylabel("车牌框数（log）")
    ax.legend(fontsize=8)
    ax.set_ylim(1, 20000)

    # (c) 框高度分布（test）
    ax = axes[1, 0]
    heights = [it["bbox"][3] - it["bbox"][1] for items in gt["test"].values() for it in items]
    ax.hist(heights, bins=30, color="#54a24b", edgecolor="white")
    for v in (30, 45):
        ax.axvline(v, color="#e45756", linestyle="--", linewidth=1.2)
    ax.text(30.5, ax.get_ylim()[1] * 0.9, "<30px\nshort", color="#e45756", fontsize=8)
    ax.text(45.5, ax.get_ylim()[1] * 0.9, ">=45px\ntall", color="#e45756", fontsize=8)
    ax.set_title(f"(c) 测试集车牌框高度分布（n={len(heights)}，中位 {np.median(heights):.0f}px）")
    ax.set_xlabel("框高度（像素，原图 1920×1080）")
    ax.set_ylabel("数量")

    # (d) 宽高比分布
    ax = axes[1, 1]
    aspects = [(it["bbox"][2] - it["bbox"][0]) / max(1e-6, it["bbox"][3] - it["bbox"][1]) for items in gt["test"].values() for it in items]
    ax.hist(aspects, bins=30, color="#b279a2", edgecolor="white")
    ax.set_title(f"(d) 测试集车牌框宽高比分布（中位 {np.median(aspects):.2f}）")
    ax.set_xlabel("宽 / 高")
    ax.set_ylabel("数量")

    fig.suptitle("CRPD_double 数据集概览（真实道路监控，每图约 2 个车牌）", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = FIGS / "01_dataset_overview.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


def dataset_samples() -> None:
    gt = json.loads((WORK / "gt.json").read_text(encoding="utf-8"))["test"]
    names = sorted(gt.keys())
    # 选取有代表性的 12 张：包含不同分辨率/类型/小目标
    rng = np.random.default_rng(7)
    # 优先挑含 type1/type2/type3 或小框的图
    def score(name):
        items = gt[name]
        s = 0
        s += 3 * any(it["type"] in (2, 3) for it in items)
        s += 2 * any(it["type"] == 1 for it in items)
        s += 2 * any((it["bbox"][3] - it["bbox"][1]) < 28 for it in items)
        return s
    ranked = sorted(names, key=lambda n: (-score(n), n))
    chosen = ranked[:8]
    rest = [n for n in names if n not in chosen]
    chosen += list(rng.choice(rest, size=12 - len(chosen), replace=False))
    tiles = []
    for name in chosen:
        img = cv2.imread(str(SRC / "test" / "images" / name))
        for it in gt[name]:
            quad = np.array(it["quad"], dtype=np.float32)
            x1, y1, x2, y2 = it["bbox"]
            color = (0, 0, 255) if it["type"] == 0 else (0, 165, 255) if it["type"] == 1 else (255, 0, 255) if it["type"] == 2 else (255, 255, 0)
            cv2.polylines(img, [quad.astype(np.int32)], True, color, 3)
            cv2.putText(img, f"t{it['type']} {it['text']}", (int(x1), max(20, int(y1) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        img = cv2.resize(img, (640, 360))
        cv2.putText(img, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[i * 3:(i + 1) * 3]) for i in range(4)]
    grid = np.vstack(rows)
    out = FIGS / "02_dataset_samples_gt.png"
    cv2.imwrite(str(out), grid)
    print("saved", out, chosen)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    dataset_overview()
    dataset_samples()
