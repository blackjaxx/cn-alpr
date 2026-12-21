"""训练 YOLO 车牌检测器（Ultralytics），并导出 ONNX。

用法示例：
  python training/train_detector.py \
    --data data/synthetic/det/data.yaml --model yolov8n.pt \
    --imgsz 416 --epochs 20 --batch 16 --device mps \
    --name plate_det_demo --export-onnx models/plate_detector.onnx
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="训练 YOLO 车牌检测器并导出 ONNX")
    p.add_argument("--data", required=True, help="YOLO data.yaml")
    p.add_argument("--model", default="yolov8n.pt", help="预训练权重，如 yolov8n.pt / yolo11s.pt / yolo26s.pt")
    p.add_argument("--imgsz", type=int, default=416)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="mps", help="mps / cpu / cuda:0 / auto")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--project", default="runs/detect")
    p.add_argument("--name", default="plate_det")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--out-pt", default="models/plate_detector.pt")
    p.add_argument("--export-onnx", default="models/plate_detector.onnx")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-export", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        seed=args.seed,
        patience=args.patience,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        plots=False,
        verbose=True,
    )
    save_dir = Path(getattr(results, "save_dir", Path(args.project) / args.name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"训练完成但未找到 best.pt: {best_pt}")
    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_pt)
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
    }
    if not args.no_export:
        onnx_path = Path(args.export_onnx)
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        exported = det.export(format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=True, dynamic=False)
        exported_path = Path(str(exported))
        if exported_path.resolve() != onnx_path.resolve():
            shutil.copy2(exported_path, onnx_path)
        meta["onnx"] = str(onnx_path)
        print(f"[onnx] 已导出 {onnx_path}")
    meta_path = out_pt.with_name("plate_detector_meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[info] best checkpoint: {out_pt}")
    print(f"[info] meta: {meta_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
