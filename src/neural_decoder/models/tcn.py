"""Causal temporal convolutional network matching the historical TCN-V1."""
from __future__ import annotations

import torch
import torch.nn as nn

TCN_SIZES = (32, 64, 64, 64)
KERNEL_SIZE = 3
DROPOUT = 0.10


class Chomp1d(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.n = int(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.n == 0 else x[:, :, : -self.n].contiguous()


class TemporalBlock(nn.Module):
    """Two causal dilated convolutions with residual connection."""

    def __init__(self, cin: int, cout: int, k: int, d: int, drop: float = 0.1):
        super().__init__()
        p = (k - 1) * d
        self.c1 = nn.Conv1d(cin, cout, k, padding=p, dilation=d)
        self.ch1 = Chomp1d(p)
        self.a1 = nn.ReLU()
        self.do1 = nn.Dropout(drop)
        self.c2 = nn.Conv1d(cout, cout, k, padding=p, dilation=d)
        self.ch2 = Chomp1d(p)
        self.a2 = nn.ReLU()
        self.do2 = nn.Dropout(drop)
        self.ds = nn.Conv1d(cin, cout, 1) if cin != cout else None
        self.af = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x if self.ds is None else self.ds(x)
        z = self.do1(self.a1(self.ch1(self.c1(x))))
        z = self.do2(self.a2(self.ch2(self.c2(z))))
        return self.af(z + r)


class TCNDecoder(nn.Module):
    """Causal TCN with four residual blocks and a linear 2-D velocity head."""

    def __init__(
        self,
        n_channels: int,
        sizes: tuple[int, ...] = TCN_SIZES,
        k: int = KERNEL_SIZE,
        drop: float = DROPOUT,
    ):
        super().__init__()
        layers = []
        for i, cout in enumerate(sizes):
            layers.append(
                TemporalBlock(
                    n_channels if i == 0 else sizes[i - 1],
                    cout,
                    k,
                    2 ** i,
                    drop,
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(sizes[-1], 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.tcn(x.transpose(1, 2))[:, :, -1])


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_mb(model: nn.Module) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)


def receptive_field(sizes: tuple[int, ...] = TCN_SIZES, k: int = KERNEL_SIZE) -> int:
    return 1 + sum(2 * (k - 1) * (2 ** i) for i in range(len(sizes)))
