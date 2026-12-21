"""Non-TCN decoder baselines and competing causal architectures."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from neural_decoder.models.tcn import TemporalBlock, TCNDecoder

WINDOW = 64
MODEL_NAMES = [
    "Mean Velocity",
    "Ridge",
    "MLP",
    "GRU",
    "LSTM",
    "TCN-Small",
    "TCN-V1",
    "Causal Transformer",
    "TCN-Attention",
]


class MLPDecoder(nn.Module):
    def __init__(self, n_channels: int, window: int = WINDOW, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_channels * window, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RecurrentDecoder(nn.Module):
    def __init__(self, n_channels: int, recurrent_type: str, hidden_size: int = 32):
        super().__init__()
        self.recurrent_type = recurrent_type
        if recurrent_type == "GRU":
            self.rnn = nn.GRU(n_channels, hidden_size, batch_first=True)
        elif recurrent_type == "LSTM":
            self.rnn = nn.LSTM(n_channels, hidden_size, batch_first=True)
        else:
            raise ValueError(recurrent_type)
        self.head = nn.Linear(hidden_size, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.rnn(x)
        return self.head(z[:, -1])


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = WINDOW):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CausalTransformerDecoder(nn.Module):
    def __init__(
        self,
        n_channels: int,
        d_model: int = 64,
        nhead: int = 4,
        layers: int = 2,
        ff: int = 128,
        drop: float = 0.1,
        window: int = WINDOW,
    ):
        super().__init__()
        self.inp = nn.Linear(n_channels, d_model)
        self.pos = PositionalEncoding(d_model, max_len=window)
        enc = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            ff,
            drop,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, 2)
        self.register_buffer(
            "mask", torch.triu(torch.ones(window, window, dtype=torch.bool), 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pos(self.inp(x))
        z = self.enc(z, mask=self.mask[: z.size(1), : z.size(1)])
        return self.head(z[:, -1])


class TCNAttentionDecoder(nn.Module):
    def __init__(
        self,
        n_channels: int,
        tcns: tuple[int, ...] = (32, 64),
        d_model: int = 64,
        nhead: int = 4,
        layers: int = 2,
        ff: int = 128,
        drop: float = 0.1,
        window: int = WINDOW,
    ):
        super().__init__()
        ls = []
        for i, cout in enumerate(tcns):
            ls.append(
                TemporalBlock(
                    n_channels if i == 0 else tcns[i - 1], cout, 3, 2 ** i, drop
                )
            )
        self.tcn = nn.Sequential(*ls)
        self.proj = nn.Linear(tcns[-1], d_model)
        self.pos = PositionalEncoding(d_model, max_len=window)
        enc = nn.TransformerEncoderLayer(
            d_model,
            nhead,
            ff,
            drop,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d_model, 2)
        self.register_buffer(
            "mask", torch.triu(torch.ones(window, window, dtype=torch.bool), 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        z = self.pos(self.proj(z))
        z = self.enc(z, mask=self.mask[: z.size(1), : z.size(1)])
        return self.head(z[:, -1])


class FixedMean(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.register_buffer("v", torch.tensor(value, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v.expand(x.shape[0], -1)


class RidgeWrapper(nn.Module):
    def __init__(self, coef, intercept, history_bins: int):
        super().__init__()
        self.register_buffer("coef", torch.tensor(coef, dtype=torch.float32))
        self.register_buffer("intercept", torch.tensor(intercept, dtype=torch.float32))
        self.h = int(history_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, -self.h :, :].reshape(x.shape[0], -1) @ self.coef.T + self.intercept


def build_model(name: str, n_channels: int, window: int = WINDOW) -> nn.Module:
    if name == "MLP":
        return MLPDecoder(n_channels, window=window)
    if name == "GRU":
        return RecurrentDecoder(n_channels, "GRU", 32)
    if name == "LSTM":
        return RecurrentDecoder(n_channels, "LSTM", 32)
    if name == "TCN-Small":
        return TCNDecoder(n_channels, (32, 32))
    if name == "TCN-V1":
        return TCNDecoder(n_channels, (32, 64, 64, 64))
    if name == "Causal Transformer":
        return CausalTransformerDecoder(n_channels, window=window)
    if name == "TCN-Attention":
        return TCNAttentionDecoder(n_channels, window=window)
    raise ValueError(name)
