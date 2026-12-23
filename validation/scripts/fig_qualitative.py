#!/usr/bin/env python3
"""定性对比图：识别裁剪样例、成功/失败案例、方法并排对比（PIL 渲染中文）。"""
from __future__ import annotations

import os

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

RES = ROOT / "results"


def rpath(name: str) -> Path:
    """优先读取 results/ 下的新结果；否则读取随仓库分发的 results/raw/ 原始输出。"""
    p = RES / name
    return p if p.exists() else RES / "raw" / name
FIGS = ROOT / "figures"
WORK = ROOT / "work" / "crpd_double"
SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))

GREEN = (60, 200, 60)
RED = (50, 50, 230)
YELLOW = (0, 220, 255)
FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
_FONTS: dict[int, ImageFont.FreeTypeFont] = {}


def _font(size: int):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.truetype(FONT_PATH, size)
    return _FONTS[size]


def put_cn(img: np.ndarray, text: str, org: tuple[int, int], color_bgr, size: int = 16) -> None:
    """在 BGR 图上绘制中文文本（PIL），带黑色描边。"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
    d.text((int(org[0]), int(org[1])), text, font=_font(size), fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def load_gt(split: str = "test") -> dict:
    return json.loads((WORK / "gt.json").read_text(encoding="utf-8"))[split]


def norm(t: str) -> str:
    return M._norm_text(t)


def tile_annotate(img, items, preds, title, thr=0.0, size=(640, 360), label_size=15, title_size=18):
    h0, w0 = img.shape[:2]
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    sx, sy = size[0] / w0, size[1] / h0

    def sc(b):
        return [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]

    for it in items:
        x1, y1, x2, y2 = [int(v) for v in sc(it["bbox"])]
        cv2.rectangle(out, (x1, y1), (x2, y2), YELLOW, 2)
        put_cn(out, f"GT {it['text']}", (x1, max(0, y1 - label_size - 2)), YELLOW, label_size)
    for p in sorted(preds, key=lambda x: -x.get("score", 0)):
        if p.get("score", 1.0) < thr:
            continue
        x1, y1, x2, y2 = [int(v) for v in sc(p["bbox"])]
        text = p.get("text", "")
        ok = any(
            M.bbox_iou(np.array(p["bbox"]), np.array([it["bbox"]]))[0] >= 0.6 and norm(text) == norm(it["text"])
            for it in items
        )
        col = GREEN if ok else RED
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        conf = p.get("confidence", p.get("score", 0))
        tag = "" if p.get("accepted", True) else " 拒识"
        put_cn(out, f"{text} {conf:.2f}{tag}", (x1, min(out.shape[0] - label_size - 2, y2 + 2)), col, label_size)
    bar = np.zeros((38, size[0], 3), dtype=np.uint8) + 30
    put_cn(bar, title, (8, 7), (255, 255, 255), title_size)
    return np.vstack([bar, out])


def make_grid(tiles, cols: int, out_path: Path):
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(tiles[0]))
        rows.append(np.hstack(row))
    cv2.imwrite(str(out_path), np.vstack(rows))


def rec_crops_figure():
    recs = json.loads((rpath("lprnet_crpd_test_rec.json")).read_text(encoding="utf-8"))["records"]
    recs = [r for r in recs if r["clean"]]
    correct = sorted([r for r in recs if r["raw"] == r["gt"]], key=lambda r: -r["conf"])[:8]
    wrong = sorted([r for r in recs if r["raw"] != r["gt"] and len(r["raw"]) == len(r["gt"]) and r["raw"][0] != r["gt"][0]], key=lambda r: -r["conf"])[:8]
    tiles = []
    for r, col in [(r, GREEN) for r in correct] + [(r, RED) for r in wrong]:
        img = cv2.imread(str(WORK / "rec" / "crops" / "test" / f"{Path(r['image']).stem}__{r['plate_idx']}.jpg"))
        img = cv2.resize(img, (380, 114), interpolation=cv2.INTER_LINEAR)
        tile = np.zeros((114 + 30, 380, 3), dtype=np.uint8) + 30
        tile[30:] = img
        put_cn(tile, f"GT {r['gt']} → {r['raw']} ({r['conf']:.2f})", (6, 5), col, 15)
        tiles.append(tile)
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(FIGS / "03_rec_crops_examples.png"), np.vstack(rows))
    print("saved 03_rec_crops_examples.png")


def pipeline_figures():
    path = rpath("finetuned_test_preds.json")
    if not path.exists():
        print("finetuned preds missing, skip qualitative pipeline figures")
        return
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    thr = summary["e2e"]["finetuned"]["val_thr"]
    gt = load_gt("test")
    preds = json.loads(path.read_text(encoding="utf-8"))["images"]
    names = sorted(gt.keys())

    success, fail_cats = [], {"missed": [], "prov_wrong": [], "rejected": [], "fp": []}
    for name in names:
        items = gt[name]
        plist = [p for p in preds.get(name, []) if p["score"] >= thr]
        acc = [p for p in plist if p.get("accepted")]
        matched = [False] * len(items)
        all_ok = True
        has_fp = False
        for p in sorted(acc, key=lambda x: -x["score"]):
            ious = [M.bbox_iou(np.array(p["bbox"]), np.array([it["bbox"]]))[0] for it in items]
            j = int(np.argmax(ious)) if ious else -1
            if j >= 0 and ious[j] >= 0.6 and not matched[j]:
                matched[j] = True
                if norm(p["text"]) != norm(items[j]["text"]):
                    all_ok = False
            else:
                has_fp = True
                all_ok = False
        if not all(matched):
            all_ok = False
        if all_ok and len(items) >= 2:
            success.append(name)
        for j, it in enumerate(items):
            if matched[j]:
                continue
            rej_hit = any((not p.get("accepted")) and M.bbox_iou(np.array(p["bbox"]), np.array([it["bbox"]]))[0] >= 0.6 for p in plist)
            best_iou = max([M.bbox_iou(np.array(p["bbox"]), np.array([it["bbox"]]))[0] for p in plist], default=0.0)
            if rej_hit:
                fail_cats["rejected"].append(name)
            elif best_iou >= 0.3 or (it["bbox"][3] - it["bbox"][1]) < 30:
                fail_cats["missed"].append(name)
        for p in acc:
            ious = [M.bbox_iou(np.array(p["bbox"]), np.array([it["bbox"]]))[0] for it in items]
            j = int(np.argmax(ious)) if ious else -1
            if j >= 0 and ious[j] >= 0.6 and norm(p["text"]) != norm(items[j]["text"]):
                if len(p["text"]) == len(items[j]["text"]) and p["text"][0] != items[j]["text"][0]:
                    fail_cats["prov_wrong"].append(name)
        if has_fp:
            fail_cats["fp"].append(name)

    def uniq(seq):
        out = []
        for s in seq:
            if s not in out:
                out.append(s)
        return out

    sel_ok = uniq(success)[:8]
    tiles = [tile_annotate(cv2.imread(str(SRC / "test" / "images" / n)), gt[n], preds[n], f"成功样例  {n}", thr) for n in sel_ok]
    make_grid(tiles, 4, FIGS / "10_qualitative_success.png")
    print("saved 10_qualitative_success.png", sel_ok)

    chosen, labels = [], []
    for cat, lab in [("prov_wrong", "失败：省份识别错误"), ("rejected", "失败：被规则拒识"), ("missed", "失败：漏检/定位偏差"), ("fp", "失败：误检/重复框")]:
        for n in uniq(fail_cats[cat])[:2]:
            if n not in chosen:
                chosen.append(n)
                labels.append(lab)
    tiles = [tile_annotate(cv2.imread(str(SRC / "test" / "images" / n)), gt[n], preds[n], f"{lab}  {n}", thr) for n, lab in zip(chosen, labels)]
    make_grid(tiles, 4, FIGS / "10b_qualitative_failures.png")
    print("saved 10b_qualitative_failures.png", list(zip(chosen, labels)))


def method_samples():
    summary = json.loads((RES / "summary.json").read_text(encoding="utf-8"))
    gt = load_gt("test")
    methods = [
        ("demo", "cn-alpr 演示 (zero-shot)", "demo_test_preds.json"),
        ("fastalpr", "FastALPR (zero-shot)", "fastalpr_test_preds.json"),
        ("hyperlpr3", "HyperLPR3 (zero-shot)", "hyperlpr_test_preds.json"),
        ("yolo26n", "YOLO26n 微调检测", "yolo26n_test_preds.json"),
    ]
    if (rpath("finetuned_test_preds.json")).exists():
        methods.append(("finetuned", "cn-alpr 微调管线", "finetuned_test_preds.json"))
    preds_all, thrs = {}, {}
    for k, label, fname in methods:
        if not (rpath(fname)).exists():
            continue
        preds_all[k] = json.loads((rpath(fname)).read_text(encoding="utf-8"))["images"]
        if k == "finetuned":
            thrs[k] = summary["e2e"]["finetuned"]["val_thr"]
        elif k == "demo":
            thrs[k] = summary["detection"]["demo"]["val_thr"]
        elif k in summary["detection"]:
            thrs[k] = summary["detection"][k]["val_thr"]
        else:
            thrs[k] = 0.0
    keys = [k for k, _, _ in methods if k in preds_all]
    labels = {k: l for k, l, _ in methods}

    def brightness(name):
        img = cv2.imread(str(SRC / "test" / "images" / name), cv2.IMREAD_GRAYSCALE)
        return float(img.mean()) if img is not None else 0

    names = sorted(gt.keys())
    night = min(names, key=brightness)
    yellow = next(n for n in names if any(it["type"] == 1 for it in gt[n]))
    double = next((n for n in names if any(it["type"] == 2 for it in gt[n])), yellow)
    small = next(n for n in names if any((it["bbox"][3] - it["bbox"][1]) < 26 for it in gt[n]))
    sel = []
    for n in [double, yellow, small, night]:
        if n not in sel:
            sel.append(n)
    tiles = []
    for n in sel:
        img = cv2.imread(str(SRC / "test" / "images" / n))
        row = [tile_annotate(img, gt[n], preds_all[k].get(n, []), f"{labels[k]} | {n}", thrs.get(k, 0.0), size=(600, 338), label_size=14, title_size=17) for k in keys]
        tiles.append(np.hstack(row))
    cv2.imwrite(str(FIGS / "16_method_samples.png"), np.vstack(tiles))
    print("saved 16_method_samples.png", sel)


if __name__ == "__main__":
    rec_crops_figure()
    pipeline_figures()
    method_samples()
