"""Phase 3/4 benchmark orchestration: 13 sessions x 9 decoder families."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from neural_decoder.evaluation.metrics import (
    PredictionIntegrityError,
    inv_y,
    metrics,
    prediction_integrity,
    validate_xy,
)
from neural_decoder.models import (
    MODEL_NAMES,
    FixedMean,
    RidgeWrapper,
    build_model,
    count_params,
    param_mb,
    receptive_field,
)
from neural_decoder.training.dataset import make_npy_loader
from neural_decoder.training.loop import (
    file_mb,
    fit_ridge,
    latency,
    predict,
    stable_experiment_seed,
    train,
)
from neural_decoder.utils.io import write_json

EVALUATION_PROTOCOL = "phase3_4_final_v3_integrity_controls"


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def run_dir(output_root: Path, session_row: dict, model_name: str) -> Path:
    return (
        output_root
        / "runs"
        / safe_name(session_row["subject"])
        / safe_name(session_row["session"])
        / safe_name(model_name)
    )


def complete(run_path: Path) -> bool:
    metrics_path = run_path / "metrics.json"
    if not metrics_path.exists():
        return False
    try:
        record = json.loads(metrics_path.read_text())
    except Exception:
        return False
    required = [
        "y_test_normalized.npy",
        "y_pred_normalized.npy",
        "y_test_physical.npy",
        "y_pred_physical.npy",
    ]
    return bool(
        record.get("status") == "complete"
        and record.get("evaluation_protocol") == EVALUATION_PROTOCOL
        and record.get("prediction_exact_match") is False
        and all((run_path / f).exists() for f in required)
    )


def run_one(
    session_row: dict,
    model_name: str,
    output_root: str | Path,
    cfg: dict,
    device: torch.device,
    resume: bool = True,
) -> dict:
    """Train or evaluate one session/model pair with integrity guards."""
    output_root = Path(output_root)
    d = Path(session_row["path"])
    rd = run_dir(output_root, session_row, model_name)
    rd.mkdir(parents=True, exist_ok=True)
    metrics_path = rd / "metrics.json"
    if resume and complete(rd):
        return json.loads(metrics_path.read_text())

    Xtr = np.load(d / "X_train.npy", mmap_mode="r")
    Ytr = np.load(d / "Y_train.npy", mmap_mode="r")
    Yv = np.load(d / "Y_val.npy", mmap_mode="r")
    Yt = np.load(d / "Y_test.npy", mmap_mode="r")
    n_channels = int(Xtr.shape[2])
    muy = np.asarray(np.load(d / "velocity_mu.npy"), dtype=np.float32)
    sigy = np.asarray(np.load(d / "velocity_sigma.npy"), dtype=np.float32)
    assert np.all(sigy > 0)
    seed = stable_experiment_seed(
        f"{session_row['subject']}/{session_row['session']}/{model_name}",
        seed=int(cfg.get("seed", 42)),
    )
    protocol = cfg.get("evaluation_protocol", EVALUATION_PROTOCOL)
    base = {
        "status": "running",
        "evaluation_protocol": protocol,
        "subject": session_row["subject"],
        "session": session_row["session"],
        "model": model_name,
        "n_channels": n_channels,
        "window": 64,
        "target_rate_hz": 50,
        "dt_s": 0.02,
        "seed": seed,
        "device": str(device),
        "n_train": int(len(Ytr)),
        "n_val": int(len(Yv)),
        "n_test": int(len(Yt)),
    }
    write_json(base, metrics_path)

    batch_size = int(cfg.get("batch_size", 256))
    num_workers = int(cfg.get("num_workers", 0))
    pin = device.type == "cuda"
    tr = make_npy_loader(d, "train", batch_size, True, num_workers, pin)
    va = make_npy_loader(d, "val", batch_size, False, num_workers, pin)
    te = make_npy_loader(d, "test", batch_size, False, num_workers, pin)
    y_true_norm = np.asarray(Yt, dtype=np.float32)

    if model_name == "Mean Velocity":
        mean_y = np.asarray(np.mean(Ytr, axis=0), dtype=np.float32)
        pred_norm = np.repeat(mean_y[None, :], len(y_true_norm), axis=0)
        val_pred = np.repeat(mean_y[None, :], len(Yv), axis=0)
        model = FixedMean(mean_y)
        best_val = float(np.mean((np.asarray(Yv) - val_pred) ** 2))
        best_epoch = 0
        params = 0
        pmb = 0.0
        torch.save(
            {"type": "fixed_mean", "value": mean_y, "evaluation_protocol": protocol},
            rd / "model.pt",
        )
    elif model_name == "Ridge":
        history = int(cfg.get("ridge_history_bins", 16))
        alpha = float(cfg.get("ridge_alpha", 1.0))
        ridge_model, val_pred, pred_norm = fit_ridge(d, history, alpha)
        model = RidgeWrapper(ridge_model.coef_, ridge_model.intercept_, history)
        best_val = float(np.mean((np.asarray(Yv) - val_pred) ** 2))
        best_epoch = 0
        params = int(ridge_model.coef_.size + ridge_model.intercept_.size)
        pmb = float(
            (ridge_model.coef_.nbytes + ridge_model.intercept_.nbytes) / (1024 ** 2)
        )
        np.savez_compressed(
            rd / "ridge_coefficients.npz",
            coef=ridge_model.coef_,
            intercept=ridge_model.intercept_,
        )
        torch.save(
            {
                "type": "ridge_wrapper",
                "state_dict": model.state_dict(),
                "history_bins": history,
                "alpha": alpha,
                "evaluation_protocol": protocol,
            },
            rd / "model.pt",
        )
    else:
        model = build_model(model_name, n_channels)
        params = count_params(model)
        pmb = param_mb(model)
        checkpoint_path = rd / "model.pt"
        model, history, best_val, best_epoch = train(
            model,
            tr,
            va,
            checkpoint_path,
            seed,
            device,
            max_epochs=int(cfg.get("max_epochs", 15)),
            patience=int(cfg.get("early_stopping_patience", 3)),
            learning_rate=float(cfg.get("learning_rate", 1e-3)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            grad_clip_norm=float(cfg.get("grad_clip_norm", 1.0)),
            evaluation_protocol=protocol,
        )
        history.to_csv(rd / "history.csv", index=False)
        pred_norm = predict(model, te, device)

    y_true_norm, pred_norm = validate_xy(y_true_norm, pred_norm)
    integrity = prediction_integrity(y_true_norm, pred_norm)
    if integrity["prediction_exact_match"]:
        raise PredictionIntegrityError(
            "CRITICAL: predictions exactly match the test targets. Run rejected."
        )

    y_true_physical = inv_y(y_true_norm, muy, sigy)
    y_pred_physical = inv_y(pred_norm, muy, sigy)
    record = {}
    record.update(metrics(y_true_norm, pred_norm, "norm"))
    record.update(metrics(y_true_physical, y_pred_physical, "physical"))
    record.update(integrity)
    record.update(
        {
            "params": int(params),
            "parameter_mb": float(pmb),
            "checkpoint_mb": file_mb(rd / "model.pt"),
            "best_val_loss_norm": float(best_val),
            "best_epoch": int(best_epoch),
        }
    )
    if model_name == "TCN-Small":
        record["receptive_field_bins"] = int(receptive_field((32, 32)))
    elif model_name == "TCN-V1":
        record["receptive_field_bins"] = int(receptive_field((32, 64, 64, 64)))
    elif model_name == "TCN-Attention":
        record["receptive_field_bins"] = int(receptive_field((32, 64)))
    else:
        record["receptive_field_bins"] = 0

    np.save(rd / "y_test_normalized.npy", y_true_norm)
    np.save(rd / "y_pred_normalized.npy", pred_norm)
    np.save(rd / "y_test_physical.npy", y_true_physical)
    np.save(rd / "y_pred_physical.npy", y_pred_physical)

    for prefix, dev in [("device_latency", device), ("cpu_latency", torch.device("cpu"))]:
        stats = latency(
            model,
            n_channels,
            dev,
            warm=int(cfg.get("latency_warmup", 50)),
            iters=int(cfg.get("latency_iters", 300)),
            deadline_ms=float(cfg.get("deadline_ms", 20.0)),
        )
        for key, value in stats.items():
            record[f"{prefix}_{key}"] = value

    final_record = {
        **base,
        "status": "complete",
        "evaluation_protocol": protocol,
        **record,
    }
    write_json(final_record, metrics_path)
    return final_record


def run_benchmark(
    sessions: list[dict],
    output_root: str | Path,
    cfg: dict | None = None,
    models: list[str] | None = None,
    device: str | None = None,
    resume: bool = True,
) -> list[dict]:
    """Run the 9-model benchmark for all supplied sessions."""
    cfg = cfg or {}
    models = models or cfg.get("models", MODEL_NAMES)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    plan = [(s, m) for s in sessions for m in models]
    results, failures = [], []
    for index, (session_row, model_name) in enumerate(plan, start=1):
        print(f"[{index}/{len(plan)}] {session_row['subject']}/{session_row['session']}/{model_name}")
        try:
            record = run_one(session_row, model_name, output_root, cfg, device_obj, resume)
            results.append(record)
        except Exception as exc:  # noqa: BLE001
            failure = {
                "subject": session_row["subject"],
                "session": session_row["session"],
                "model": model_name,
                "error_type": type(exc).__name__,
                "error": repr(exc),
            }
            failures.append(failure)
            write_json(failure, run_dir(output_root, session_row, model_name) / "failure.json")
            print("FAILED:", failure)
    import pandas as pd

    pd.DataFrame(results).to_csv(output_root / "all_experiments.csv", index=False)
    pd.DataFrame(failures).to_csv(output_root / "failures.csv", index=False)
    return results
