#!/usr/bin/env python3
"""把 CCPD / CCPD-Green 目录转换成检测（YOLO）与识别（LPRNet）训练数据。

输出结构：
  out/det/images/{train,val}/*.jpg
  out/det/labels/{train,val}/*.txt      # YOLO 格式，class 0 = 单行车牌
  out/det/data.yaml
  out/rec/images/{train,val}/*.jpg      # 透视矫正后的车牌裁剪
  out/rec/labels.csv                    # path,text,split
  out/rec/charset.json
  out/stats.json

用法：
  python scripts/prepare_ccpd.py --ccpd-dir /data/CCPD2019 --out-dir data/ccpd --limit 20000
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2

# 允许直接运行 scripts/ 下的脚本
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cn_alpr.charset import save_charset  # noqa: E402
from training.ccpd import crop_plate_by_record, parse_ccpd_filename, yolo_label_line  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="转换 CCPD 数据集为 YOLO + LPRNet 训练格式")
    p.add_argument("--ccpd-dir", required=True, help="CCPD 图片目录（可递归）")
    p.add_argument("--out-dir", default="data/ccpd")
    p.add_argument("--limit", type=int, default=0, help="最多处理多少张（0 表示全部）")
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--symlink", action="store_true", help="检测图片用软链接而非复制（节省磁盘）")
    p.add_argument("--rec-width", type=int, default=160)
    p.add_argument("--rec-height", type=int, default=48)
    args = p.parse_args(argv)

    src_dir = Path(args.ccpd_dir)
    if not src_dir.is_dir():
        print(f"CCPD 目录不存在: {src_dir}", file=sys.stderr)
        return 2
    files = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if args.limit > 0:
        files = files[: args.limit]
    if not files:
        print("未找到图片文件", file=sys.stderr)
        return 2
    random.Random(args.seed).shuffle(files)
    val_n = int(round(len(files) * args.val_ratio))
    split_of = {}
    for i, f in enumerate(files):
        split_of[f] = "val" if i < val_n else "train"

    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    for sub in ["det/images/train", "det/images/val", "det/labels/train", "det/labels/val", "rec/images/train", "rec/images/val"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_charset(out / "rec" / "charset.json")

    rows: list[dict] = []
    stats = Counter()
    reasons = Counter()
    for i, f in enumerate(files):
        split = split_of[f]
        try:
            rec = parse_ccpd_filename(f.name)
            img = cv2.imread(str(f))
            if img is None:
                raise ValueError("无法读取图片")
            h, w = img.shape[:2]
            # 检测图片
            dst_img = out / "det" / "images" / split / f"{f.stem}.jpg"
            if args.symlink:
                dst_img.symlink_to(f.resolve())
            else:
                shutil.copy2(f, dst_img)
            label = yolo_label_line(rec.bbox, w, h, class_id=0)
            (out / "det" / "labels" / split / f"{f.stem}.txt").write_text(label + "\n", encoding="utf-8")
            # 识别裁剪
            crop = crop_plate_by_record(img, rec, (args.rec_width, args.rec_height))
            rec_rel = f"images/{split}/{f.stem}.jpg"
            cv2.imwrite(str(out / "rec" / rec_rel), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            rows.append({"path": rec_rel, "text": rec.text, "split": split})
            stats[f"{split}_ok"] += 1
            stats["total_ok"] += 1
            if len(rec.text) == 8:
                stats["green_8char"] += 1
        except Exception as exc:  # noqa: BLE001
            stats["skipped"] += 1
            reasons[str(exc).split(":")[0][:80]] += 1
            if stats["skipped"] <= 5:
                print(f"[skip] {f.name}: {exc}", file=sys.stderr)
        if (i + 1) % 5000 == 0:
            print(f"[progress] {i + 1}/{len(files)} ok={stats['total_ok']} skipped={stats['skipped']}")

    with open(out / "rec" / "labels.csv", "w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=["path", "text", "split"])
        writer.writeheader()
        writer.writerows(rows)

    data_yaml = (
        f"path: {str((out / 'det').resolve())}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n  0: plate\n"
        "nc: 1\n"
    )
    (out / "det" / "data.yaml").write_text(data_yaml, encoding="utf-8")
    summary = dict(stats)
    summary["skip_reasons"] = dict(reasons)
    summary["source_files"] = len(files)
    (out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
