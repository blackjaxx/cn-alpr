#!/usr/bin/env python3
"""训练 YOLO26n 变体（多种子 / 单类消融 / 同分布划分），与主检测器同超参，并导出 ONNX。

主检测器（seed 42，18 轮，batch 32，imgsz 640，optimizer=auto，cos_lr，deterministic）的
设置与 Ultralytics args.yaml 一致；本脚本用于复现同设置的其余变体。
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=str(Path(__file__).resolve().parents[1] / "work" / "runs"))
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single-cls", action="store_true")
    ap.add_argument("--out-pt", required=True)
    ap.add_argument("--export-onnx", required=True)
    ap.add_argument("--meta-out", required=True)
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=0,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        deterministic=True,
        optimizer="auto",
        cos_lr=True,
        close_mosaic=10,
        single_cls=args.single_cls,
        plots=False,
        verbose=True,
    )
    save_dir = Path(args.project) / args.name
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise FileNotFoundError(best)
    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_pt)
    det = YOLO(str(out_pt))
    names = det.names if isinstance(det.names, dict) else {i: n for i, n in enumerate(det.names)}
    meta = {
        "arch": "YOLO",
        "base_model": args.model,
        "input_size": int(args.imgsz),
        "num_classes": len(names),
        "class_names": [names[i] for i in sorted(names)],
        "output_format": "auto",
        "keypoints": 0,
        "train_dir": str(save_dir),
        "seed": args.seed,
        "epochs": args.epochs,
        "note": args.note,
    }
    onnx_path = Path(args.export_onnx)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    exported = det.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False)
    exported_path = Path(str(exported))
    if exported_path.resolve() != onnx_path.resolve():
        shutil.copy2(exported_path, onnx_path)
    Path(args.meta_out).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done]", args.name, "seed", args.seed, "best", out_pt, "meta", args.meta_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
