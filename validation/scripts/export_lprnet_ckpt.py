#!/usr/bin/env python3
"""从已保存的 LPRNet-CN checkpoint 导出 ONNX 与 meta（用于训练被中断但 checkpoint 已落盘的情况）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cn-alpr"))
sys.path.insert(0, str(ROOT / "cn-alpr" / "training"))
from lprnet import LPRNet  # noqa: E402
from train_recognizer import export_lprnet_onnx, write_meta  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    charset = ckpt["charset"]
    h, w = int(ckpt["img_height"]), int(ckpt["img_width"])
    model = LPRNet(num_classes=len(charset))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    export_lprnet_onnx(model, args.onnx, h, w, opset=17)
    write_meta(args.meta, charset, h, w, {"val_acc": ckpt.get("val_acc"), "epoch": ckpt.get("epoch")})
    print("[done]", args.onnx, "val_acc", ckpt.get("val_acc"), "epoch", ckpt.get("epoch"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
