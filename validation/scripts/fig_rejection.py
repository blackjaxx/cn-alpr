#!/usr/bin/env python3
"""拒识策略对比图：均值置信度 vs 省份字符概率/熵。"""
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


def main() -> None:
    ent_all = json.loads((rpath("lprnet_crpd_entropy.json")).read_text(encoding="utf-8"))
    ent = [e for e in ent_all if e["clean"]]
    recs = [r for r in json.loads((rpath("lprnet_crpd_test_rec.json")).read_text(encoding="utf-8"))["records"] if r["clean"]]
    assert len(ent) == len(recs), (len(ent), len(recs))
    conf_map = {(r["image"], r["plate_idx"]): r for r in recs}
    # 记录顺序与 records 一致，直接按顺序配对
    rows = []
    for e, r in zip(ent, recs):
        rows.append({"gt": e["gt"], "raw": e["raw"], "ok": e["raw"] == e["gt"], "p0": e["p0"], "h0": e["h0"], "conf": r["conf"]})
    n = len(rows)

    def curve(score, keep_fn, grid):
        xs, ys = [], []
        for g in grid:
            kept = [r for r in rows if keep_fn(r, g)]
            if not kept:
                continue
            xs.append(len(kept) / n)
            ys.append(sum(r["ok"] for r in kept) / len(kept))
        return xs, ys

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax = axes[0]
    x1, y1 = curve("conf", lambda r, g: r["conf"] >= g, np.arange(0.0, 1.0, 0.02))
    x2, y2 = curve("p0", lambda r, g: r["p0"] >= g, np.arange(0.5, 1.0, 0.005))
    x3, y3 = curve("h0", lambda r, g: r["h0"] <= g, np.arange(0.05, 2.0, 0.05))
    ax.plot(x1, y1, label="当前：整牌平均置信度阈值", color="#9e9e9e", linewidth=2)
    ax.plot(x2, y2, label="省份字符 top-1 概率阈值", color="#1e88e5", linewidth=2)
    ax.plot(x3, y3, label="省份字符熵阈值", color="#43a047", linewidth=2)
    ax.axhline(sum(r["ok"] for r in rows) / n, color="#e53935", linestyle="--", linewidth=1.2, label=f"不拒识准确率 {sum(r['ok'] for r in rows)/n:.3f}")
    ax.set_xlabel("覆盖率 Coverage")
    ax.set_ylabel("覆盖样本上的整牌准确率")
    ax.set_title("(a) 拒识策略：覆盖率–准确率曲线（LPRNet-CN 微调，测试集 2188 牌）")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=8, loc="lower left")
    ax.set_xlim(0.35, 1.01)
    ax.set_ylim(0.5, 1.0)

    ax = axes[1]
    h_ok = [r["h0"] for r in rows if r["ok"]]
    h_bad = [r["h0"] for r in rows if not r["ok"]]
    bins = np.linspace(0, 2.0, 40)
    ax.hist(h_ok, bins=bins, alpha=0.65, label=f"识别正确 (n={len(h_ok)})", color="#43a047", density=True)
    ax.hist(h_bad, bins=bins, alpha=0.65, label=f"识别错误 (n={len(h_bad)})", color="#e53935", density=True)
    ax.set_xlabel("省份字符预测分布的熵（越低越确定）")
    ax.set_ylabel("密度")
    ax.set_title("(b) 省份字符熵在正确/错误样本上的分布")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, linestyle="--")

    fig.suptitle("识别拒识改进分析：用省份字符不确定性替代整牌平均置信度", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIGS / "17_rejection_analysis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    main()
