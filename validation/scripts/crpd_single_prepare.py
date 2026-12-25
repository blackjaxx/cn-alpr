#!/usr/bin/env python3
"""把 CRPD_single 的 test 划分转换为与 CRPD_double 一致的 gt.json + 识别裁剪 + labels.csv。

输出：work/crpd_single/{gt.json, stats.json, rec/labels.csv, rec/crops/test/*.jpg}
"""
from __future__ import annotations

import os

import collections
import csv
import json
import sys
from pathlib import Path

import cv2

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
from cn_alpr.charset import ALNUM, CHARSET, LETTERS, PROVINCES  # noqa: E402
from cn_alpr.image_ops import crop_box, splice_double_layer  # noqa: E402

SRC = Path(os.environ.get("CRPD_SINGLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_single")))
OUT = Path(__file__).resolve().parents[1] / "work" / "crpd_single"
CHARSET_SET = set(CHARSET)
SPLIT = "test"


def parse_label_file(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(" ")
        if len(parts) < 10:
            continue
        vals = [float(v) for v in parts[:8]]
        quad = [[vals[i], vals[i + 1]] for i in range(0, 8, 2)]
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        items.append({"quad": quad, "bbox": [min(xs), min(ys), max(xs), max(ys)], "type": int(parts[8]), "text": parts[9].strip()})
    return items


def is_clean(text: str) -> bool:
    if not text or "字" in text or any(c not in CHARSET_SET for c in text):
        return False
    if len(text) == 7:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:6])
    if len(text) == 8:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:])
    return False


def main() -> int:
    (OUT / "rec" / "crops" / SPLIT).mkdir(parents=True, exist_ok=True)
    gt = {SPLIT: {}}
    rows = []
    type_counter = collections.Counter()
    prov = collections.Counter()
    n_img = n_plate = n_clean = 0
    for lbl_path in sorted((SRC / SPLIT / "labels").glob("*.txt")):
        stem = lbl_path.stem
        img_path = SRC / SPLIT / "images" / f"{stem}.jpg"
        if not img_path.exists():
            continue
        items = parse_label_file(lbl_path)
        if not items:
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        n_img += 1
        gt_items = []
        for idx, it in enumerate(items):
            n_plate += 1
            type_counter[str(it["type"])] += 1
            clean = is_clean(it["text"])
            n_clean += int(clean)
            prov[it["text"][0] if it["text"] else "?"] += 1
            crop, _ = crop_box(image, tuple(it["bbox"]), margin=0.04)
            crop_rel = ""
            if crop is not None and crop.size > 0 and crop.shape[0] >= 4 and crop.shape[1] >= 4:
                crop = splice_double_layer(crop, (160, 48)) if it["type"] == 2 else cv2.resize(crop, (160, 48), interpolation=cv2.INTER_LINEAR)
                crop_name = f"{stem}__{idx}.jpg"
                cv2.imwrite(str(OUT / "rec" / "crops" / SPLIT / crop_name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                crop_rel = f"crops/{SPLIT}/{crop_name}"
                rows.append({"path": crop_rel, "text": it["text"], "split": SPLIT, "type": it["type"], "image": f"{stem}.jpg", "plate_idx": idx, "clean": int(clean)})
            gt_items.append({"bbox": [round(v, 2) for v in it["bbox"]], "quad": [[round(v, 2) for v in p] for p in it["quad"]], "type": it["type"], "text": it["text"], "clean": bool(clean), "crop": crop_rel})
        gt[SPLIT][f"{stem}.jpg"] = gt_items
    (OUT / "gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    with open(OUT / "rec" / "labels.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "text", "split", "type", "image", "plate_idx", "clean"])
        w.writeheader(); w.writerows(rows)
    stats = {"split": SPLIT, "images": n_img, "plates": n_plate, "clean_plates": n_clean, "types": dict(type_counter), "provinces": dict(prov.most_common())}
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k != "provinces"}, ensure_ascii=False))
    print("top provinces:", prov.most_common(8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
