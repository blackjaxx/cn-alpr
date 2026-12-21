"""识别数据集：读取 labels.csv（path,text,split），做在线增强与 CTC 批处理。"""
from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from cn_alpr.charset import CHARSET, CHAR_TO_INDEX


def read_labels_csv(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    base = Path(path).resolve().parent
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            p = Path(row["path"])
            if not p.is_absolute():
                p = base / p
            rows.append(
                {
                    "path": str(p),
                    "text": row["text"].strip(),
                    "split": (row.get("split") or "train").strip().lower(),
                }
            )
    return rows


class PlateRecDataset(Dataset):
    def __init__(
        self,
        rows: list[dict],
        charset: list[str] | None = None,
        img_height: int = 32,
        img_width: int = 128,
        train: bool = True,
        augment: bool = True,
    ):
        self.rows = rows
        self.charset = list(charset or CHARSET)
        self.char_to_index = {c: i for i, c in enumerate(self.charset)}
        self.img_height = int(img_height)
        self.img_width = int(img_width)
        self.train = train
        self.augment = augment and train

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, img: np.ndarray, rng: random.Random) -> np.ndarray:
        h, w = img.shape[:2]
        # 亮度/对比度
        alpha = rng.uniform(0.72, 1.28)
        beta = rng.uniform(-22, 22)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        # 轻微仿射（旋转/缩放/平移）
        if rng.random() < 0.6:
            angle = rng.uniform(-4.0, 4.0)
            scale = rng.uniform(0.95, 1.05)
            tx = rng.uniform(-2.0, 2.0)
            ty = rng.uniform(-1.5, 1.5)
            m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
            m[0, 2] += tx
            m[1, 2] += ty
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # 模糊
        if rng.random() < 0.3:
            k = rng.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        # 噪声
        if rng.random() < 0.25:
            noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(2.0, 9.0), img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = cv2.imread(row["path"])
        if img is None:
            raise FileNotFoundError(f"无法读取识别样本: {row['path']}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_width, self.img_height), interpolation=cv2.INTER_LINEAR)
        if self.augment:
            rng = random.Random((idx + 1) * 1000003 + random.randint(0, 10**6))
            img = self._augment(img, rng)
        x = img.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        text = row["text"]
        target = [self.char_to_index[c] for c in text if c in self.char_to_index]
        if len(target) != len(text):
            missing = [c for c in text if c not in self.char_to_index]
            raise ValueError(f"标签包含字符集外字符 {missing}: {text!r} ({row['path']})")
        t_len = max(1, self.img_width // 4)
        return torch.from_numpy(x), torch.tensor(target, dtype=torch.long), t_len, text


def collate_fn(batch):
    images = torch.stack([b[0] for b in batch], dim=0)
    targets = torch.tensor([i for b in batch for i in b[1].tolist()], dtype=torch.long)
    target_lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    input_lengths = torch.tensor([b[2] for b in batch], dtype=torch.long)
    texts = [b[3] for b in batch]
    return images, targets, input_lengths, target_lengths, texts
