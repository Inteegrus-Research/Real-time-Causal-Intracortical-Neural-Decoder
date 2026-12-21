"""Deployment input/output contract helpers.

The deployed model expects historical Phase-2 scaled counts, not raw integer
spike counts. These functions make that contract explicit and testable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

WINDOW_BINS = 64
N_CHANNELS = 21


def load_stats(stats_dir: str | Path) -> dict[str, np.ndarray]:
    d = Path(stats_dir)
    return {
        "neural_mu": np.fromfile(d / "neural_mu.bin", dtype=np.float32),
        "neural_sigma": np.fromfile(d / "neural_sigma.bin", dtype=np.float32),
        "velocity_mu": np.fromfile(d / "velocity_mu.bin", dtype=np.float32),
        "velocity_sigma": np.fromfile(d / "velocity_sigma.bin", dtype=np.float32),
    }


def normalize_scaled_counts(
    counts: np.ndarray,
    neural_mu: np.ndarray,
    neural_sigma: np.ndarray,
) -> np.ndarray:
    """Apply sqrt, then train-only channel z-score to scaled counts."""
    x = np.asarray(counts, dtype=np.float32)
    mu = np.asarray(neural_mu, dtype=np.float32)
    sigma = np.asarray(neural_sigma, dtype=np.float32)
    return ((np.sqrt(np.maximum(x, 0.0)) - mu) / sigma).astype(np.float32)


def denormalize_velocity(
    pred_norm: np.ndarray,
    velocity_mu: np.ndarray,
    velocity_sigma: np.ndarray,
) -> np.ndarray:
    p = np.asarray(pred_norm, dtype=np.float32)
    mu = np.asarray(velocity_mu, dtype=np.float32).reshape(1, -1)
    sigma = np.asarray(velocity_sigma, dtype=np.float32).reshape(1, -1)
    return (p * sigma + mu).astype(np.float32)


def reconstruct_scaled_counts(
    x_norm: np.ndarray,
    neural_mu: np.ndarray,
    neural_sigma: np.ndarray,
) -> np.ndarray:
    """Invert normalization back to stored scaled-count space."""
    x = np.asarray(x_norm, dtype=np.float32)
    mu = np.asarray(neural_mu, dtype=np.float32)
    sigma = np.asarray(neural_sigma, dtype=np.float32)
    return np.square(np.maximum(x * sigma + mu, 0.0)).astype(np.float32)


def verify_golden(golden_dir: str | Path, stats_dir: str | Path) -> dict:
    """Check stored golden normalization/denormalization consistency."""
    g = Path(golden_dir)
    stats = load_stats(stats_dir)
    counts = np.fromfile(g / "input_counts.bin", dtype=np.float32).reshape(
        WINDOW_BINS, N_CHANNELS
    )
    norm = np.fromfile(g / "input_normalized.bin", dtype=np.float32).reshape(
        WINDOW_BINS, N_CHANNELS
    )
    out_norm = np.fromfile(g / "output_normalized.bin", dtype=np.float32).reshape(1, 2)
    out_phys = np.fromfile(g / "output_physical.bin", dtype=np.float32).reshape(1, 2)
    reconstructed = normalize_scaled_counts(
        counts, stats["neural_mu"], stats["neural_sigma"]
    )
    denorm = denormalize_velocity(
        out_norm, stats["velocity_mu"], stats["velocity_sigma"]
    )
    return {
        "input_normalization_max_abs_error": float(np.max(np.abs(reconstructed - norm))),
        "output_denormalization_max_abs_error": float(np.max(np.abs(denorm - out_phys))),
        "input_scaled_count_max": float(np.max(counts)),
        "golden_shapes": {
            "input_counts": list(counts.shape),
            "input_normalized": list(norm.shape),
            "output_normalized": list(out_norm.shape),
            "output_physical": list(out_phys.shape),
        },
    }
