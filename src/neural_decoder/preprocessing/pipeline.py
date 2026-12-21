"""Phase-2 orchestration: raw NWB files to per-session numpy artifacts."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from neural_decoder.data.nwb import discover_nwb_files, load_native_session
from neural_decoder.preprocessing.signals import (
    WINDOW_BINS,
    calculate_session_stats,
    create_trial_windows,
    map_trials_to_grid,
    normalize_session,
    process_session,
    split_trials,
)
from neural_decoder.utils.io import write_json


def process_one_file(
    nwb_path: str | Path,
    artifact_root: str | Path,
    phase2_config: dict,
) -> dict:
    """Process one NWB file and write its historical Phase-2 artifacts."""
    native = load_native_session(nwb_path)
    session = process_session(
        native,
        target_rate_hz=float(phase2_config.get("target_rate_hz", 50.0)),
        legacy_count_scaling=bool(phase2_config.get("legacy_count_scaling", True)),
    )
    window_bins = int(phase2_config.get("window_bins", WINDOW_BINS))
    session["trial_map"] = map_trials_to_grid(
        session["timestamps"], session["trials"], window_bins=window_bins
    )
    train_ids, val_ids, test_ids = split_trials(
        session["trial_map"],
        seed=int(phase2_config.get("random_seed", 42)),
        train_fraction=float(phase2_config.get("train_fraction", 0.70)),
        val_fraction=float(phase2_config.get("val_fraction", 0.15)),
    )
    stats = calculate_session_stats(session, train_ids)
    normalize_session(session, stats)

    out_dir = Path(artifact_root) / str(session["subject"]) / str(session["session"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "subject": session["subject"],
        "session": session["session"],
        "n_channels": session["n_channels"],
        "native_rate_hz": session["native_rate_hz"],
        "target_rate_hz": session["target_rate_hz"],
        "n_trials_original": int(len(session["trials"])),
        "n_trials_usable": int(len(session["trial_map"])),
        "n_train_trials": len(train_ids),
        "n_val_trials": len(val_ids),
        "n_test_trials": len(test_ids),
    }
    for split, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        X, Y, meta = create_trial_windows(session, ids, window_bins=window_bins)
        np.save(out_dir / f"X_{split}.npy", X)
        np.save(out_dir / f"Y_{split}.npy", Y)
        meta.to_csv(out_dir / f"metadata_{split}.csv", index=False)
        summary[f"n_{split}"] = int(len(Y))
    np.save(out_dir / "neural_mu.npy", session["neural_mu"])
    np.save(out_dir / "neural_sigma.npy", session["neural_sigma"])
    np.save(out_dir / "velocity_mu.npy", session["velocity_mu"])
    np.save(out_dir / "velocity_sigma.npy", session["velocity_sigma"])
    return summary


def run_phase2(
    raw_root: str | Path,
    artifact_root: str | Path,
    report_root: str | Path | None = None,
    phase2_config: dict | None = None,
    dandiset_id: str = "000404",
) -> list[dict]:
    """Process all discovered NWB files and write a manifest and summary."""
    cfg = phase2_config or {}
    files = discover_nwb_files(raw_root, dandiset_id=dandiset_id)
    if not files:
        raise FileNotFoundError(f"No NWB files found under {raw_root}")
    summaries = []
    for path in files:
        print(f"Processing {path}")
        summaries.append(process_one_file(path, artifact_root, cfg))
    artifact_root = Path(artifact_root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    pd.DataFrame(summaries).to_csv(artifact_root / "session_manifest.csv", index=False)
    spec = {
        "dandiset": dandiset_id,
        "target_rate_hz": float(cfg.get("target_rate_hz", 50.0)),
        "window_bins": int(cfg.get("window_bins", WINDOW_BINS)),
        "random_seed": int(cfg.get("random_seed", 42)),
        "train_fraction": float(cfg.get("train_fraction", 0.70)),
        "val_fraction": float(cfg.get("val_fraction", 0.15)),
        "test_fraction": float(cfg.get("test_fraction", 0.15)),
        "legacy_count_scaling": bool(cfg.get("legacy_count_scaling", True)),
        "unit_policy": cfg.get("unit_policy", "legacy_no_conversion"),
        "note": (
            "Historical Phase-2 behavior. Raw NWB target units differ by subject "
            "(monk_g cm, monk_j m); no conversion is applied unless a future user "
            "implements and validates a corrected pipeline."
        ),
    }
    write_json(spec, artifact_root / "phase2_specification.json")
    if report_root is not None:
        Path(report_root).mkdir(parents=True, exist_ok=True)
        write_json({"sessions": summaries}, Path(report_root) / "phase2_summary.json")
    return summaries
