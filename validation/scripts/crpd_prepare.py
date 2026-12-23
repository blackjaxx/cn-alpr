#!/usr/bin/env python3
"""把 CRPD_double 转换为本项目可用的 YOLO 检测集与识别裁剪集。

源：$CRPD_DOUBLE_DIR/{train,val,test}/{images,labels}（默认 data/CRPD_double）
标注行：x1 y1 x2 y2 x3 y3 x4 y4 type content
  type: 0 蓝牌, 1 单层黄牌, 2 双层黄牌, 3 白牌
  content: 车牌文本；'字' 为 CRPD 对不可辨认字符的占位符

输出（validation/work/crpd_double）：
  det/data.yaml, det/images/{train,val,test}/*.jpg（符号链接原图）, det/labels/...
  rec/crops/{train,val,test}/*.jpg  识别裁剪（检测框外扩 4%，双层牌 2:5 拼接）
  rec/labels.csv
  gt.json, stats.json
"""
from __future__ import annotations

import collections
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

CN_ALPR = Path(__file__).resolve().parents[2]  # 仓库根目录（cn-alpr 工程）
sys.path.insert(0, str(CN_ALPR))
from cn_alpr.charset import ALNUM, CHARSET, LETTERS, PROVINCES  # noqa: E402
from cn_alpr.image_ops import crop_box, splice_double_layer  # noqa: E402

SRC = Path(os.environ.get("CRPD_DOUBLE_DIR", str(Path(__file__).resolve().parents[2] / "data" / "CRPD_double")))
OUT = Path(__file__).resolve().parents[1] / "work" / "crpd_double"
CHARSET_SET = set(CHARSET)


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
        items.append(
            {
                "quad": quad,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
                "type": int(parts[8]),
                "text": parts[9].strip(),
            }
        )
    return items


def is_clean(text: str) -> bool:
    if not text or "字" in text:
        return False
    if any(c not in CHARSET_SET for c in text):
        return False
    if len(text) == 7:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:6])
    if len(text) == 8:
        return text[0] in PROVINCES and text[1] in LETTERS and all(c in ALNUM for c in text[2:])
    return False


def main() -> int:
    for sub in [
        "det/images/train", "det/images/val", "det/images/test",
        "det/labels/train", "det/labels/val", "det/labels/test",
        "rec/crops/train", "rec/crops/val", "rec/crops/test",
    ]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    gt: dict[str, dict[str, list[dict]]] = {}
    rows: list[dict] = []
    stats: dict = {"splits": {}, "charset_missing": []}

    for split in ("train", "val", "test"):
        img_dir = SRC / split / "images"
        lbl_dir = SRC / split / "labels"
        links: list[tuple[str, str]] = []
        n_img = n_plate = n_clean = 0
        type_counter = collections.Counter()
        char_counter = collections.Counter()
        crop_idx = 0
        gt[split] = {}

        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            stem = lbl_path.stem
            img_path = img_dir / f"{stem}.jpg"
            if not img_path.exists():
                continue
            items = parse_label_file(lbl_path)
            if not items:
                continue
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            h, w = image.shape[:2]
            n_img += 1
            links.append((str(img_path), str(OUT / "det" / "images" / split / f"{stem}.jpg")))
            yolo_lines = []
            gt_items = []
            for idx, it in enumerate(items):
                x1, y1, x2, y2 = it["bbox"]
                bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
                cls = 1 if it["type"] == 2 else 0
                yolo_lines.append(
                    f"{cls} {((x1 + x2) / 2) / w:.6f} {((y1 + y2) / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}"
                )
                n_plate += 1
                type_counter[str(it["type"])] += 1
                char_counter.update(it["text"])
                clean = is_clean(it["text"])
                n_clean += int(clean)
                # 识别裁剪：与推理一致，bbox 外扩 4%；双层牌按 2:5 拼接
                crop, _ = crop_box(image, tuple(it["bbox"]), margin=0.04)
                if crop is None or crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 4:
                    crop_rel = ""
                else:
                    if cls == 1:
                        crop = splice_double_layer(crop, (160, 48))
                    else:
                        crop = cv2.resize(crop, (160, 48), interpolation=cv2.INTER_LINEAR)
                    crop_name = f"{stem}__{idx}.jpg"
                    crop_path = OUT / "rec" / "crops" / split / crop_name
                    cv2.imwrite(str(crop_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    crop_rel = f"crops/{split}/{crop_name}"
                    rows.append(
                        {
                            "path": crop_rel,
                            "text": it["text"],
                            "split": split,
                            "type": it["type"],
                            "image": f"{stem}.jpg",
                            "plate_idx": idx,
                            "clean": int(clean),
                        }
                    )
                gt_items.append(
                    {
                        "bbox": [round(v, 2) for v in it["bbox"]],
                        "quad": [[round(v, 2) for v in p] for p in it["quad"]],
                        "type": it["type"],
                        "text": it["text"],
                        "clean": bool(clean),
                        "crop": crop_rel,
                    }
                )
            (OUT / "det" / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(yolo_lines) + "\n", encoding="utf-8"
            )
            gt[split][f"{stem}.jpg"] = gt_items
        # 批量创建符号链接
        if links:
            script = "\n".join(f"ln -sf '{src}' '{dst}'" for src, dst in links)
            subprocess.run(["bash", "-c", script], check=True)
        stats["splits"][split] = {
            "images": n_img,
            "plates": n_plate,
            "clean_plates": n_clean,
            "types": dict(type_counter),
            "chars": dict(sorted(char_counter.items())),
        }
        print(split, stats["splits"][split]["images"], stats["splits"][split]["plates"], "clean", n_clean, "types", dict(type_counter))

    missing = sorted({c for s in stats["splits"].values() for c in s["chars"] if c not in CHARSET_SET})
    stats["charset_missing"] = missing
    (OUT / "det" / "data.yaml").write_text(
        f"path: {(OUT / 'det').resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: single\n  1: double\nnc: 2\n",
        encoding="utf-8",
    )
    with open(OUT / "rec" / "labels.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "text", "split", "type", "image", "plate_idx", "clean"])
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("charset missing:", missing)
    print("rows", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
