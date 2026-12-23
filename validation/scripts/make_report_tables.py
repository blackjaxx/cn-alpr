#!/usr/bin/env python3
"""从 results/summary.json 生成 Markdown 表格，供报告引用。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def fmt(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> None:
    s = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    out = []

    out.append("### 检测对比表\n")
    out.append("| 方法 | 类型 | AP50 | AP75 | AP50:95 | val阈值 | P | R | F1 | 单图延迟(ms) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in s["detection"].items():
        a = r["at_val_thr"]
        out.append(
            f"| {r['name']} | {r['kind']} | {fmt(r['ap50'])} | {fmt(r['ap75'])} | {fmt(r['ap50_95'])} | {r['val_thr']:.2f} | "
            f"{fmt(a['precision'])} | {fmt(a['recall'])} | {fmt(a['f1'])} | {fmt(r['timing_ms'].get('mean_ms'), 1)} |"
        )
    out.append("")

    out.append("### 检测按尺寸分层（AP50 / Recall@val阈值）\n")
    out.append("| 方法 | 短 <30px AP50 / R | 中 30–45px AP50 / R | 高 ≥45px AP50 / R |")
    out.append("|---|---:|---:|---:|")
    for k, r in s["detection"].items():
        cells = []
        for key in ("short(<30px)", "mid(30-45px)", "tall(>=45px)"):
            b = r["by_size"][key]
            cells.append(f"{fmt(b['ap50'])} / {fmt(b['recall'])}")
        out.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    out.append("")

    out.append("### 检测按类型召回（Recall@val阈值）\n")
    out.append("| 方法 | 蓝牌 (n=2025) | 单层黄牌 (n=165) | 双层黄牌 (n=12) | 白牌 (n=2) |")
    out.append("|---|---:|---:|---:|---:|")
    for k, r in s["detection"].items():
        b = r["by_type"]
        out.append(
            f"| {r['name']} | {fmt(b['blue']['recall'])} | {fmt(b['yellow_single']['recall'])} | "
            f"{fmt(b['yellow_double']['recall'])} | {fmt(b['white']['recall'])} |"
        )
    out.append("")

    out.append("### 端到端对比表（CRPD 口径：IoU>0.6 且文本完全一致）\n")
    out.append("| 管线 | 类型 | val阈值 | 接受口径 P | R | F1 | 原始输出 P | R | F1 | 单图延迟(ms) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in s["e2e"].items():
        a, b = r["accepted"], r["raw"]
        out.append(
            f"| {r['name']} | {r['kind']} | {r['val_thr']:.2f} | {fmt(a['precision'])} | {fmt(a['recall'])} | {fmt(a['f1'])} | "
            f"{fmt(b['precision'])} | {fmt(b['recall'])} | {fmt(b['f1'])} | {fmt(r['timing_ms'].get('mean_ms'), 1)} |"
        )
    out.append("")

    out.append("### 端到端按类型召回（接受口径）\n")
    out.append("| 管线 | 蓝牌 | 单层黄牌 | 双层黄牌 | 白牌 | clean 子集召回 |")
    out.append("|---|---:|---:|---:|---:|---:|")
    for k, r in s["e2e"].items():
        a = r["accepted"]
        rt = a["recall_by_type"]
        out.append(
            f"| {r['name']} | {fmt(rt.get('0'))} | {fmt(rt.get('1'))} | {fmt(rt.get('2'))} | {fmt(rt.get('3'))} | {fmt(a['clean']['recall'])} |"
        )
    out.append("")

    out.append("### 识别对比表（oracle 裁剪，clean n=2188）\n")
    out.append("| 识别器 | 类型 | 整牌准确率 | CER | 接受率 | 接受样本准确率 | 覆盖率×准确率 | 延迟(ms/牌) |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for k, r in s["recognition"].items():
        out.append(
            f"| {r['name']} | {r['kind']} | {fmt(r['exact_raw'])} | {fmt(r['cer'])} | {fmt(r['accepted'])} | "
            f"{fmt(r['accepted_acc'])} | {fmt(r['coverage_exact'])} | {fmt(r['timing_ms'].get('mean_ms'), 2)} |"
        )
    out.append("")

    out.append("### 识别按车牌类型（整牌准确率）\n")
    out.append("| 识别器 | 蓝牌 | 单层黄牌 | 双层黄牌 | 白牌 |")
    out.append("|---|---:|---:|---:|---:|")
    for k, r in s["recognition"].items():
        pt = r["per_type"]
        out.append(
            f"| {r['name']} | {fmt(pt.get('0', {}).get('exact_raw'))} | {fmt(pt.get('1', {}).get('exact_raw'))} | "
            f"{fmt(pt.get('2', {}).get('exact_raw'))} | {fmt(pt.get('3', {}).get('exact_raw'))} |"
        )
    out.append("")
    text = "\n".join(out)
    (RES / "tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
