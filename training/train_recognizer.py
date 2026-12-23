"""训练 LPRNet-CN 识别模型（PyTorch + CTC），并导出 ONNX。

用法示例：
  python training/train_recognizer.py \
    --labels data/synthetic/rec/labels.csv \
    --out models/lprnet.pt --epochs 12 --batch-size 64 --device auto \
    --export-onnx models/lprnet.onnx
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cn_alpr.charset import CHARSET, BLANK_INDEX, load_charset
from training.lprnet import LPRNet, count_parameters
from training.rec_dataset import PlateRecDataset, collate_fn, read_labels_csv


def select_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ctc_supported(device: torch.device) -> bool:
    try:
        loss = nn.CTCLoss(blank=0, zero_infinity=True)
        log_probs = torch.randn(10, 2, 5, device=device).log_softmax(-1).requires_grad_(True)
        targets = torch.tensor([1, 2, 3], dtype=torch.long, device=device)
        out = loss(
            log_probs,
            targets,
            torch.tensor([10, 10], dtype=torch.long, device=device),
            torch.tensor([2, 1], dtype=torch.long, device=device),
        )
        out.backward()
        return True
    except Exception:  # noqa: BLE001
        return False


def resolve_device(name: str) -> torch.device:
    device = select_device(name)
    if device.type == "mps" and not ctc_supported(device):
        print("[warn] 当前 PyTorch 的 MPS 后端不支持 CTCLoss，自动回退到 CPU。")
        device = torch.device("cpu")
    return device


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, charset: list[str]) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=False, reduction="mean")
    total_loss, total = 0.0, 0
    correct = 0
    for images, targets, input_lengths, target_lengths, texts in loader:
        images = images.to(device)
        targets = targets.to(device)
        input_lengths = input_lengths.to(device)
        target_lengths = target_lengths.to(device)
        logits = model(images)
        log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
        loss = loss_fn(log_probs, targets, input_lengths, target_lengths)
        total_loss += float(loss.item()) * images.size(0)
        total += images.size(0)
        preds = model.greedy_text(logits, charset, BLANK_INDEX)
        correct += sum(int(p == t) for p, t in zip(preds, texts))
    return total_loss / max(1, total), correct / max(1, total)


def export_lprnet_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    img_height: int,
    img_width: int,
    opset: int = 17,
) -> None:
    """导出静态 batch=1 的 ONNX（同时验证输出形状）。"""
    import onnx
    import onnxruntime as ort

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, img_height, img_width)
    kwargs = dict(
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **kwargs)
    except TypeError:  # 兼容没有 dynamo 参数的旧版本
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **kwargs)
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: dummy.numpy()})[0]
    if out.ndim != 3 or out.shape[0] != 1:
        raise RuntimeError(f"导出的 ONNX 输出形状异常: {out.shape}")
    print(f"[onnx] 已导出 {onnx_path}  output={tuple(out.shape)}")


def write_meta(path: str | Path, charset: list[str], img_h: int, img_w: int, extra: dict | None = None) -> None:
    meta = {
        "charset": list(charset),
        "blank_index": BLANK_INDEX,
        "img_height": int(img_h),
        "img_width": int(img_w),
        "num_classes": len(charset),
        "arch": "LPRNet-CN",
    }
    if extra:
        meta.update(extra)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def train(args: argparse.Namespace) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = resolve_device(args.device)
    print(f"[info] device={device}")
    charset = load_charset(args.charset) if args.charset else list(CHARSET)
    rows = read_labels_csv(args.labels)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    if not val_rows:
        random.Random(args.seed).shuffle(rows)
        cut = max(1, int(len(rows) * 0.9))
        train_rows, val_rows = rows[:cut], rows[cut:]
    if not train_rows:
        raise ValueError("训练集为空，请检查 labels.csv 的 split 列")
    print(f"[info] train={len(train_rows)} val={len(val_rows)} charset={len(charset)}")

    train_ds = PlateRecDataset(train_rows, charset, args.img_height, args.img_width, train=True)
    val_ds = PlateRecDataset(val_rows, charset, args.img_height, args.img_width, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    model = LPRNet(num_classes=len(charset), dropout=args.dropout).to(device)
    if getattr(args, "init", None):
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        print(f"[info] 从 {args.init} 初始化权重 (val_acc={ckpt.get('val_acc')})")
    print(f"[info] LPRNet 参数量: {count_parameters(model) / 1e6:.2f}M")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.02)
    loss_fn = nn.CTCLoss(blank=BLANK_INDEX, zero_infinity=False, reduction="mean")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_acc = -1.0
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running_loss, seen = 0.0, 0
        for images, targets, input_lengths, target_lengths, _texts in train_loader:
            images = images.to(device)
            targets = targets.to(device)
            input_lengths = input_lengths.to(device)
            target_lengths = target_lengths.to(device)
            logits = model(images)
            log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)
            loss = loss_fn(log_probs, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)
            seen += images.size(0)
        scheduler.step()
        val_loss, val_acc = evaluate(model, val_loader, device, charset)
        train_loss = running_loss / max(1, seen)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "sec": time.time() - t0})
        print(f"[epoch {epoch:03d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={scheduler.get_last_lr()[0]:.2e} time={time.time() - t0:.1f}s")
        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "num_classes": len(charset),
                    "charset": charset,
                    "img_height": args.img_height,
                    "img_width": args.img_width,
                    "val_acc": best_acc,
                    "epoch": epoch,
                },
                out_path,
            )
    if not out_path.exists():
        torch.save(
            {
                "state_dict": model.state_dict(),
                "num_classes": len(charset),
                "charset": charset,
                "img_height": args.img_height,
                "img_width": args.img_width,
                "val_acc": best_acc,
                "epoch": args.epochs,
            },
            out_path,
        )
    ckpt = torch.load(out_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    meta_path = Path(args.meta_out) if args.meta_out else out_path.with_suffix(".json")
    write_meta(meta_path, charset, args.img_height, args.img_width, {"val_acc": best_acc})
    print(f"[info] best val_acc={best_acc:.4f}, checkpoint={out_path}, meta={meta_path}")
    if args.export_onnx:
        export_lprnet_onnx(model, args.export_onnx, args.img_height, args.img_width, opset=args.opset)
        export_path = Path(args.export_onnx)
        export_meta = (
            export_path.with_name("lprnet_meta.json")
            if export_path.name == "lprnet.onnx"
            else export_path.with_suffix(".meta.json")
        )
        if export_meta.resolve() != meta_path.resolve():
            write_meta(export_meta, charset, args.img_height, args.img_width, {"val_acc": best_acc})
    return {"best_val_acc": best_acc, "checkpoint": str(out_path), "history": history}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="训练 LPRNet-CN 车牌识别模型")
    p.add_argument("--labels", required=True, help="labels.csv（path,text,split）")
    p.add_argument("--out", default="models/lprnet.pt", help="输出 checkpoint 路径")
    p.add_argument("--charset", default=None, help="字符集 JSON（默认内置中国车牌字符集）")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--img-height", type=int, default=32)
    p.add_argument("--img-width", type=int, default=128)
    p.add_argument("--device", default="auto", help="auto / cpu / mps / cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--export-onnx", default=None, help="导出 ONNX 路径")
    p.add_argument("--meta-out", default=None, help="元数据 JSON 路径（默认与 checkpoint 同名）")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--init", default=None, help="从已有 checkpoint 初始化权重（微调用）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
