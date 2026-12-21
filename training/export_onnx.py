"""把训练好的 LPRNet checkpoint 导出为 ONNX，并写元数据。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from training.lprnet import LPRNet
from training.train_recognizer import export_lprnet_onnx, write_meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="导出 LPRNet ONNX")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True, help="输出 ONNX 路径")
    p.add_argument("--meta-out", default=None, help="输出元数据 JSON（默认与 ONNX 同目录 lprnet_meta.json）")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args(argv)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    charset = ckpt["charset"]
    img_h, img_w = int(ckpt["img_height"]), int(ckpt["img_width"])
    model = LPRNet(num_classes=len(charset))
    model.load_state_dict(ckpt["state_dict"])
    export_lprnet_onnx(model, args.out, img_h, img_w, opset=args.opset)
    meta_path = Path(args.meta_out) if args.meta_out else Path(args.out).with_name("lprnet_meta.json")
    write_meta(meta_path, charset, img_h, img_w, {"val_acc": ckpt.get("val_acc")})
    print(json.dumps({"onnx": str(args.out), "meta": str(meta_path)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
