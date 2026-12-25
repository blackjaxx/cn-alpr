#!/usr/bin/env python3
"""构造「同分布对照」划分与单类检测消融数据集。

1) 同分布对照：把 CRPD_double 官方 train（4000 图）按图随机划分（seed 0）为
   fit 70% / val_fit 10% / test_in 20%，省份分布与 train 一致（不跨省）。
   输出：
     work/crpd_double/indist/split.json
     work/crpd_double/indist/labels_indist.csv   （识别用；split 列 = train/val/test_in）
     work/crpd_double/indist/det/{train,val,test}.txt（检测用图片列表）
     work/crpd_double/indist/det/data_indist.yaml
2) 单类检测消融：把 2 类标签（single/double）合并为 1 类，硬链接图片 + 复制标签。
   输出 work/crpd_double/det_single/{images,labels}/{train,val} 与 data_single.yaml
"""
from __future__ import annotations

import csv
import json
import os
import random
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "crpd_double"
GT = WORK / "gt.json"
DET = WORK / "det_copy"
IND = WORK / "indist"
SINGLE = WORK / "det_single"
PROV = set("京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼")


def main() -> int:
    gt = json.loads(GT.read_text(encoding="utf-8"))["train"]
    images = sorted(gt.keys())
    rng = random.Random(0)
    rng.shuffle(images)
    n = len(images)
    n_fit = int(n * 0.70)
    n_val = int(n * 0.10)
    fit, val_fit, test_in = images[:n_fit], images[n_fit:n_fit + n_val], images[n_fit + n_val:]
    (IND / "det").mkdir(parents=True, exist_ok=True)
    (IND / "split.json").write_text(
        json.dumps({"seed": 0, "fit": fit, "val_fit": val_fit, "test_in": test_in}, ensure_ascii=False), encoding="utf-8"
    )

    # 省份分布核对
    for name, subset in [("fit", fit), ("val_fit", val_fit), ("test_in", test_in)]:
        c = Counter()
        nclean = 0
        for img in subset:
            for it in gt[img]:
                t = it["text"]
                c[t[0] if t and t[0] in PROV else "?"] += 1
                nclean += int(it["clean"])
        print(name, "images", len(subset), "plates", sum(c.values()), "clean", nclean, "top", c.most_common(6))

    # 识别 labels
    rows = [r for r in csv.DictReader(open(WORK / "rec" / "labels.csv", encoding="utf-8")) if int(r["clean"]) == 1]
    split_of = {**{x: "train" for x in fit}, **{x: "val" for x in val_fit}, **{x: "test_in" for x in test_in}}
    out_rows = []
    for r in rows:
        if r["split"] != "train":
            continue
        img_name = Path(r["path"]).stem.rsplit("__", 1)[0] + ".jpg"
        sp = split_of.get(img_name)
        if sp is None:
            continue
        out_rows.append({
            "path": f"../rec/{r['path']}", "text": r["text"], "split": sp,
            "type": r["type"], "image": img_name, "plate_idx": r["plate_idx"], "clean": r["clean"],
        })
    with open(IND / "labels_indist.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "text", "split", "type", "image", "plate_idx", "clean"])
        w.writeheader()
        w.writerows(out_rows)
    c = Counter(r["split"] for r in out_rows)
    print("labels_indist:", dict(c))

    # 检测图片列表（指向 det_copy 实体副本，标签同名自动对应）
    for name, subset in [("train", fit), ("val", val_fit), ("test", test_in)]:
        lines = [str((DET / "images" / "train" / img).resolve()) for img in subset]
        (IND / "det" / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (IND / "det" / "data_indist.yaml").write_text(
        f"path: {DET.resolve()}\ntrain: {IND.resolve() / 'det' / 'train.txt'}\n"
        f"val: {IND.resolve() / 'det' / 'val.txt'}\ntest: {IND.resolve() / 'det' / 'test.txt'}\n"
        "names:\n  0: single\n  1: double\nnc: 2\n",
        encoding="utf-8",
    )

    # 单类消融数据集（硬链接，不占空间）
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        (SINGLE / sub).mkdir(parents=True, exist_ok=True)
    for sp in ["train", "val"]:
        for img in sorted((DET / "images" / sp).iterdir()):
            dst = SINGLE / "images" / sp / img.name
            if not dst.exists():
                os.link(img, dst)
            src_lbl = DET / "labels" / sp / f"{img.stem}.txt"
            if src_lbl.exists():
                lines = []
                for line in src_lbl.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        parts[0] = "0"
                        lines.append(" ".join(parts))
                (SINGLE / "labels" / sp / f"{img.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (SINGLE / "data_single.yaml").write_text(
        f"path: {SINGLE.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: plate\nnc: 1\n",
        encoding="utf-8",
    )
    print("single-class dataset:", len(list((SINGLE / "images" / "train").iterdir())), len(list((SINGLE / "images" / "val").iterdir())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
