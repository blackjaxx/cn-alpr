#!/usr/bin/env python3
"""从 CRPD_single 训练集按省份均衡抽样生成额外识别裁剪，补足省份覆盖。"""
from __future__ import annotations

import os

import csv
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
from cn_alpr.charset import ALNUM, CHARSET, LETTERS, PROVINCES  # noqa: E402
from cn_alpr.image_ops import crop_box, splice_double_layer  # noqa: E402

SRC = Path(os.environ.get("CRPD_SINGLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_single")))
WORK = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
OUT_DIR = WORK / "rec" / "crops" / "train_single"
CHARSET_SET = set(CHARSET)


def is_clean(text: str) -> bool:
    if not text or "字" in text or any(c not in CHARSET_SET for c in text):
        return False
    if len(text) == 7:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:6])
    if len(text) == 8:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:])
    return False


def main() -> int:
    cap_per_prov = int(sys.argv[1]) if len(sys.argv) > 1 else 220
    seed = 42
    rng = random.Random(seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_prov: dict[str, list[tuple[Path, list[float], int, str]]] = defaultdict(list)
    for lbl in sorted((SRC / "train" / "labels").glob("*.txt")):
        lines = lbl.read_text(encoding="utf-8", errors="ignore").splitlines()
        for line in lines:
            p = line.strip().split(" ")
            if len(p) < 10:
                continue
            text = p[9].strip()
            if not is_clean(text):
                continue
            vals = [float(v) for v in p[:8]]
            xs = vals[0::2]; ys = vals[1::2]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            by_prov[text[0]].append((SRC / "train" / "images" / f"{lbl.stem}.jpg", bbox, int(p[8]), text))
            break  # CRPD_single 每图 1 牌
    selected = []
    for prov, items in sorted(by_prov.items()):
        rng.shuffle(items)
        selected.extend(items[:cap_per_prov])
    print("provinces", len(by_prov), "selected", len(selected), {k: min(len(v), cap_per_prov) for k, v in sorted(by_prov.items())})

    def work(item):
        img_path, bbox, typ, text = item
        img = cv2.imread(str(img_path))
        if img is None:
            return None
        crop, _ = crop_box(img, tuple(bbox), margin=0.04)
        if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
            return None
        if typ == 2:
            crop = splice_double_layer(crop, (160, 48))
        else:
            crop = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_LINEAR)
        return crop, text

    rows = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(work, selected))
    for i, (item, res) in enumerate(zip(selected, results)):
        if res is None:
            continue
        crop, text = res
        name = f"s{i:06d}.jpg"
        cv2.imwrite(str(OUT_DIR / name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        rows.append({"path": f"crops/train_single/{name}", "text": text, "split": "train", "type": item[2], "image": item[0].name, "plate_idx": 0, "clean": 1})
    with open(WORK / "rec" / "labels_single.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "text", "split", "type", "image", "plate_idx", "clean"])
        w.writeheader()
        w.writerows(rows)
    print("saved", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
