"""LPRNet-CN：轻量 CNN + CTC 车牌字符识别网络（PyTorch）。

结构说明：
- 输入 3×32×128（可配置高度，宽度决定时间步 T=W/4）；
- 5 个卷积阶段，宽度总下采样 4 倍，高度下采样到 1；
- 输出 (B, T, num_classes) logits，配合 CTC 损失训练，推理时 greedy 解码；
- 不含 RNN，参数量约 4.5M，适合 ONNX Runtime / 边缘部署。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _conv_bn(cin: int, cout: int, kernel: int = 3, stride: int = 1, padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, padding, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class LPRNet(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.0):
        super().__init__()
        self.num_classes = int(num_classes)
        self.stem = nn.Sequential(_conv_bn(3, 64), nn.MaxPool2d(2, 2))  # 16 x 64
        self.block2 = nn.Sequential(_conv_bn(64, 128), nn.MaxPool2d(2, 2))  # 8 x 32
        self.block3 = nn.Sequential(
            _conv_bn(128, 256),
            _conv_bn(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # 4 x 32
        )
        self.block4 = nn.Sequential(
            _conv_bn(256, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # 2 x 32
        )
        self.block5 = nn.Sequential(
            _conv_bn(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # 1 x 32
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(512, self.num_classes, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.dropout(x)
        x = self.head(x)  # B, C, 1, T
        return x.squeeze(2).permute(0, 2, 1).contiguous()  # B, T, C

    @torch.no_grad()
    def greedy_text(self, logits: torch.Tensor, charset: list[str], blank_index: int = 0) -> list[str]:
        """批量贪心解码（仅用于训练时验证准确率）。"""
        idx = logits.argmax(dim=-1).cpu().numpy()
        texts: list[str] = []
        for seq in idx:
            out: list[str] = []
            prev = -1
            for k in seq:
                k = int(k)
                if k != prev and k != blank_index:
                    out.append(charset[k])
                prev = k
            texts.append("".join(out))
        return texts


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
