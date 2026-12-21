"""Signal resampling, rebinning, target construction, and windowing.

The defaults preserve the historical Phase-2 implementation. Known defects are
kept explicit and opt-in corrections are labelled as reconstructed behavior.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TARGET_RATE_HZ = 50.0
TARGET_DT = 1.0 / TARGET_RATE_HZ
WINDOW_BINS = 64
RANDOM_SEED = 42
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15


def make_target_grid(start_time: float, end_time: float, dt: float = TARGET_DT) -> np.ndarray:
    """Create the 50 Hz target grid used by Phase 2."""
    n = int(np.floor((end_time - start_time) / dt))
    return start_time + np.arange(n, dtype=np.float64) * dt


def resample_cursor(cursor: np.ndarray, cursor_t: np.ndarray, target_t: np.ndarray) -> np.ndarray:
    """Linearly interpolate 2-D cursor position onto the target grid."""
    x = np.interp(target_t, cursor_t, cursor[:, 0])
    y = np.interp(target_t, cursor_t, cursor[:, 1])
    return np.column_stack([x, y]).astype(np.float32)


def rebin_spike_counts(
    counts: np.ndarray,
    native_t: np.ndarray,
    native_rate: float,
    target_t: np.ndarray,
    target_dt: float,
    legacy_count_scaling: bool = True,
) -> np.ndarray:
    """Integrate native binned counts over target bins.

    Historical behavior (``legacy_count_scaling=True``) multiplies counts by the
    native bin duration. This makes stored values approximately true counts
    times ``1 / native_rate``. Set ``legacy_count_scaling=False`` to recover
    true counts; this correction is reconstructed and not used by historical
    artifacts.
    """
    counts = np.asarray(counts, dtype=np.float32)
    native_t = np.asarray(native_t, dtype=np.float64)
    target_t = np.asarray(target_t, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError(f"Expected counts with shape [T, C], got {counts.shape}")
    if len(native_t) != counts.shape[0]:
        raise ValueError(
            f"Time/count mismatch: {len(native_t)} timestamps vs {counts.shape[0]} samples"
        )
    if native_rate <= 0:
        raise ValueError("native_rate must be > 0")
    if target_dt <= 0:
        raise ValueError("target_dt must be > 0")

    native_dt = 1.0 / float(native_rate)
    n_native, n_channels = counts.shape
    cumulative = np.zeros((n_native + 1, n_channels), dtype=np.float32)
    cumulative[1:] = np.cumsum(counts * np.float32(native_dt), axis=0, dtype=np.float32)

    def integral_at(times: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(native_t, times, side="right") - 1
        idx = np.clip(idx, 0, n_native - 1)
        base = cumulative[idx]
        partial_dt = (times - native_t[idx]).astype(np.float32)
        partial = counts[idx] * partial_dt[:, None]
        return base + partial

    target_counts = integral_at(target_t + target_dt) - integral_at(target_t)
    target_counts = np.maximum(target_counts, 0.0).astype(np.float32)
    if not legacy_count_scaling:
        target_counts = (target_counts * np.float32(native_rate)).astype(np.float32)
    return target_counts


def position_to_velocity(position: np.ndarray, dt: float = TARGET_DT) -> np.ndarray:
    """Derive velocity from cursor position differences (historical target)."""
    velocity = np.zeros_like(position, dtype=np.float32)
    velocity[1:] = (position[1:] - position[:-1]) / dt
    velocity[0] = velocity[1]
    return velocity


def process_session(
    native: dict[str, Any],
    target_rate_hz: float = TARGET_RATE_HZ,
    legacy_count_scaling: bool = True,
) -> dict[str, Any]:
    """Convert one native session to the 50 Hz Phase-2 representation."""
    target_dt = 1.0 / float(target_rate_hz)
    spike_start = float(native["spike_t"][0])
    spike_end = float(native["spike_t"][-1] + 1.0 / native["spike_rate"])
    cursor_start = float(native["cursor_t"][0])
    cursor_end = float(native["cursor_t"][-1] + 1.0 / native["cursor_rate"])
    start_time = max(spike_start, cursor_start)
    end_time = min(spike_end, cursor_end)
    if end_time <= start_time:
        raise ValueError(f"Invalid overlapping time range: {start_time} -> {end_time}")

    target_t = make_target_grid(start_time, end_time, dt=target_dt)
    spike_counts = rebin_spike_counts(
        counts=native["spikes"],
        native_t=native["spike_t"],
        native_rate=native["spike_rate"],
        target_t=target_t,
        target_dt=target_dt,
        legacy_count_scaling=legacy_count_scaling,
    )
    cursor_position = resample_cursor(native["cursor"], native["cursor_t"], target_t)
    velocity = position_to_velocity(cursor_position, dt=target_dt)
    spike_sqrt = np.sqrt(np.maximum(spike_counts, 0.0)).astype(np.float32)
    return {
        "subject": native["subject"],
        "session": native["session"],
        "timestamps": target_t,
        "spike_counts": spike_counts,
        "spike_sqrt": spike_sqrt,
        "cursor_position": cursor_position,
        "velocity": velocity,
        "trials": native["trials"].copy(),
        "native_rate_hz": native["spike_rate"],
        "target_rate_hz": float(target_rate_hz),
        "n_channels": native["n_channels"],
    }


def map_trials_to_grid(
    timestamps: np.ndarray,
    trials: pd.DataFrame,
    window_bins: int = WINDOW_BINS,
) -> pd.DataFrame:
    """Map trial intervals to target-grid indices; drop short trials."""
    records = []
    for trial_id, row in trials.reset_index(drop=True).iterrows():
        start = float(row["start_time"])
        stop = float(row["stop_time"])
        indices = np.where((timestamps >= start) & (timestamps <= stop))[0]
        if len(indices) < window_bins:
            continue
        records.append(
            {
                "trial_id": int(trial_id),
                "start_time": start,
                "stop_time": stop,
                "start_idx": int(indices[0]),
                "stop_idx": int(indices[-1]),
                "n_samples": int(len(indices)),
            }
        )
    return pd.DataFrame(records)


def split_trials(
    trial_map: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_fraction: float = TRAIN_FRACTION,
    val_fraction: float = VAL_FRACTION,
) -> tuple[set[int], set[int], set[int]]:
    """Split trial identifiers into disjoint train/val/test sets."""
    trial_ids = trial_map["trial_id"].to_numpy()
    rng = np.random.default_rng(seed)
    shuffled = trial_ids.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(np.floor(train_fraction * n))
    n_val = int(np.floor(val_fraction * n))
    return (
        set(shuffled[:n_train].tolist()),
        set(shuffled[n_train : n_train + n_val].tolist()),
        set(shuffled[n_train + n_val :].tolist()),
    )


def calculate_session_stats(
    session: dict[str, Any],
    train_trial_ids: set[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute train-only neural and velocity normalization statistics."""
    train_trials = session["trial_map"][
        session["trial_map"]["trial_id"].isin(train_trial_ids)
    ]
    neural_chunks = []
    velocity_chunks = []
    for _, trial in train_trials.iterrows():
        a = int(trial["start_idx"])
        b = int(trial["stop_idx"]) + 1
        neural_chunks.append(session["spike_sqrt"][a:b])
        velocity_chunks.append(session["velocity"][a:b])
    neural_train = np.concatenate(neural_chunks, axis=0)
    velocity_train = np.concatenate(velocity_chunks, axis=0)
    neural_mu = neural_train.mean(axis=0)
    neural_sigma = neural_train.std(axis=0)
    neural_sigma[neural_sigma < 1e-8] = 1.0
    velocity_mu = velocity_train.mean(axis=0)
    velocity_sigma = velocity_train.std(axis=0)
    velocity_sigma[velocity_sigma < 1e-8] = 1.0
    return (
        neural_mu.astype(np.float32),
        neural_sigma.astype(np.float32),
        velocity_mu.astype(np.float32),
        velocity_sigma.astype(np.float32),
    )


def normalize_session(
    session: dict[str, Any],
    stats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, Any]:
    """Apply train-only z-score normalization to neural and velocity arrays."""
    neural_mu, neural_sigma, velocity_mu, velocity_sigma = stats
    session["neural_mu"] = neural_mu
    session["neural_sigma"] = neural_sigma
    session["velocity_mu"] = velocity_mu
    session["velocity_sigma"] = velocity_sigma
    session["neural_normalized"] = (
        (session["spike_sqrt"] - neural_mu) / neural_sigma
    ).astype(np.float32)
    session["velocity_normalized"] = (
        (session["velocity"] - velocity_mu) / velocity_sigma
    ).astype(np.float32)
    return session


def create_trial_windows(
    session: dict[str, Any],
    trial_ids: set[int],
    window_bins: int = WINDOW_BINS,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create trial-safe causal windows ending at each target sample."""
    X_all = []
    Y_all = []
    metadata = []
    selected = session["trial_map"][session["trial_map"]["trial_id"].isin(trial_ids)]
    for _, trial in selected.iterrows():
        start_idx = int(trial["start_idx"])
        stop_idx = int(trial["stop_idx"])
        if stop_idx - start_idx + 1 < window_bins:
            continue
        for t in range(start_idx + window_bins - 1, stop_idx + 1):
            window = session["neural_normalized"][t - window_bins + 1 : t + 1]
            target = session["velocity_normalized"][t]
            X_all.append(window)
            Y_all.append(target)
            metadata.append(
                {
                    "subject": session["subject"],
                    "session": session["session"],
                    "trial_id": int(trial["trial_id"]),
                    "timestamp": float(session["timestamps"][t]),
                    "sample_index": int(t),
                }
            )
    X = np.asarray(X_all, dtype=np.float32)
    Y = np.asarray(Y_all, dtype=np.float32)
    metadata_df = pd.DataFrame(metadata)
    return X, Y, metadata_df
