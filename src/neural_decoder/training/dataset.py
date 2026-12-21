"""PyTorch datasets for frozen Phase-2 windows and Phase-5 ablations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class NpyWindowDataset(Dataset):
    def __init__(self, x_path: str | Path, y_path: str | Path):
        self.X = np.load(x_path, mmap_mode="r")
        self.Y = np.load(y_path, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.Y)

    def __getitem__(self, i: int):
        return (
            torch.from_numpy(np.asarray(self.X[i], dtype=np.float32)),
            torch.from_numpy(np.asarray(self.Y[i], dtype=np.float32)),
        )


class ArrayDataset(Dataset):
    """Phase-5 dataset: last ``context`` bins and selected channels."""

    def __init__(self, X: np.ndarray, Y: np.ndarray, context: int, channels):
        self.X = X
        self.Y = Y
        self.context = int(context)
        self.channels = np.asarray(channels, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.Y))

    def __getitem__(self, i: int):
        xx = np.asarray(self.X[i, -self.context :, :], dtype=np.float32)[:, self.channels]
        yy = np.array(self.Y[i], dtype=np.float32, copy=True)
        return (
            torch.from_numpy(np.ascontiguousarray(xx)),
            torch.from_numpy(np.ascontiguousarray(yy)),
        )


def make_npy_loader(
    session_dir: str | Path,
    split: str,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    ds = NpyWindowDataset(
        Path(session_dir) / f"X_{split}.npy", Path(session_dir) / f"Y_{split}.npy"
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


def make_array_loader(
    X: np.ndarray,
    Y: np.ndarray,
    context: int,
    channels,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    ds = ArrayDataset(X, Y, context, channels)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
