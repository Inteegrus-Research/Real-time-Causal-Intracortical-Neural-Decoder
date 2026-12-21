"""Training, prediction, latency, and ridge helpers."""
from __future__ import annotations

import random
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

from neural_decoder.evaluation.metrics import inv_y  # noqa: F401  (re-export convenience)

DEFAULT_SEED = 42
WINDOW = 64


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_experiment_seed(key: str, seed: int = DEFAULT_SEED) -> int:
    return int((seed + zlib.adler32(str(key).encode("utf-8"))) % (2 ** 31 - 1))


def predict(model: nn.Module, loader, device: torch.device) -> np.ndarray:
    """Return predictions only. Targets are never returned."""
    model.eval()
    predictions = []
    with torch.inference_mode():
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            predictions.append(model(xb).detach().cpu().numpy())
    if not predictions:
        raise RuntimeError("Prediction loader produced no batches.")
    return np.concatenate(predictions, axis=0)


def val_loss(model: nn.Module, loader, criterion, device: torch.device) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            loss = criterion(model(xb), yb)
            total += float(loss) * len(yb)
            count += len(yb)
    return total / max(count, 1)


def train(
    model: nn.Module,
    train_loader,
    val_loader,
    checkpoint_path: str | Path,
    experiment_seed: int,
    device: torch.device,
    *,
    max_epochs: int = 15,
    patience: int = 3,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    evaluation_protocol: str = "phase3_4_final_v3_integrity_controls",
):
    """Train with early stopping and save the best checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    seed_everything(experiment_seed)
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    use_amp = bool(torch.cuda.is_available())
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        running = 0.0
        count = 0
        t0 = time.perf_counter()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.cuda.amp.autocast(enabled=True):
                    loss = criterion(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
            running += float(loss) * len(yb)
            count += len(yb)
        train_loss = running / max(count, 1)
        valid_loss = val_loss(model, val_loader, criterion, device)
        epoch_time = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": valid_loss,
                "epoch_time_s": epoch_time,
            }
        )
        print(
            f"  epoch {epoch:02d} | train={train_loss:.6f} "
            f"| val={valid_loss:.6f} | {epoch_time:.1f}s"
        )
        if valid_loss < best_val - 1e-8:
            best_val = valid_loss
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val,
                    "best_epoch": best_epoch,
                    "experiment_seed": experiment_seed,
                    "evaluation_protocol": evaluation_protocol,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break
    if not checkpoint_path.exists():
        raise RuntimeError("No model checkpoint was produced.")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model, pd.DataFrame(history), best_val, best_epoch


def latency(
    model: nn.Module,
    n_channels: int,
    device: torch.device,
    window: int = WINDOW,
    warm: int = 50,
    iters: int = 300,
    deadline_ms: float = 20.0,
) -> dict:
    model = model.to(device).eval()
    x = torch.zeros(1, window, n_channels, device=device)
    samples = []
    with torch.inference_mode():
        for _ in range(warm):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(iters):
            a = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - a) * 1000.0)
    t = np.asarray(samples)
    return {
        "p50_ms": float(np.percentile(t, 50)),
        "p95_ms": float(np.percentile(t, 95)),
        "p99_ms": float(np.percentile(t, 99)),
        "p99_9_ms": float(np.percentile(t, 99.9)),
        "max_ms": float(t.max()),
        "mean_ms": float(t.mean()),
        "std_ms": float(t.std()),
        "throughput_samples_s": float(1000 / t.mean()),
        "deadline_ms": deadline_ms,
        "deadline_miss_pct": float(np.mean(t > deadline_ms) * 100.0),
    }


def file_mb(path: str | Path) -> float:
    p = Path(path)
    return p.stat().st_size / (1024 ** 2) if p.exists() else 0.0


def ridge_features(X: np.ndarray, history_bins: int = 16) -> np.ndarray:
    return np.asarray(X[:, -history_bins:, :], dtype=np.float32).reshape(len(X), -1)


def fit_ridge(
    session_dir: str | Path,
    history_bins: int = 16,
    alpha: float = 1.0,
):
    d = Path(session_dir)
    Xtr = np.load(d / "X_train.npy", mmap_mode="r")
    Ytr = np.load(d / "Y_train.npy", mmap_mode="r")
    Xv = np.load(d / "X_val.npy", mmap_mode="r")
    Xt = np.load(d / "X_test.npy", mmap_mode="r")
    model = Ridge(alpha=alpha)
    model.fit(ridge_features(Xtr, history_bins), Ytr)
    return (
        model,
        model.predict(ridge_features(Xv, history_bins)).astype(np.float32),
        model.predict(ridge_features(Xt, history_bins)).astype(np.float32),
    )
