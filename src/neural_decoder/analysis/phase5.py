"""Phase-5 TCN-V1 context-length and channel-reduction ablations."""
from __future__ import annotations

import gc
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from neural_decoder.datasets.phase2 import discover_sessions
from neural_decoder.evaluation.metrics import (
    BIN_SECONDS,
    inv_y,
    physical_metrics,
    temporal_metrics,
)
from neural_decoder.models import TCNDecoder
from neural_decoder.training.dataset import make_array_loader
from neural_decoder.training.loop import seed_everything
from neural_decoder.utils.io import write_json

DEFAULT_PROTOCOL = "phase5_tcn_ablation_v1_context_channel_subject_session_holdout"


def _inverse_y(y_norm: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    return (
        np.asarray(y_norm, dtype=np.float64) * np.asarray(sigma, dtype=np.float64).reshape(1, 2)
        + np.asarray(mu, dtype=np.float64).reshape(1, 2)
    )


def _infer(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            pred = model(xb).detach().cpu().numpy()
            ps.append(pred)
            ys.append(yb.numpy())
    if not ps:
        raise RuntimeError("Empty test/validation loader")
    return np.concatenate(ys), np.concatenate(ps)


def measure_forward_latency(
    model,
    context: int,
    n_channels: int,
    device,
    warmup: int = 20,
    iters: int = 100,
    deadline_ms: float = 20.0,
) -> dict:
    model.eval()
    x = torch.zeros((1, int(context), int(n_channels)), dtype=torch.float32, device=device)
    samples = []
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        for _ in range(iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples.append((time.perf_counter() - t0) * 1000.0)
    a = np.asarray(samples, dtype=float)
    return {
        "kaggle_device_batch1_latency_mean_ms": float(np.mean(a)),
        "kaggle_device_batch1_latency_std_ms": float(np.std(a)),
        "kaggle_device_batch1_latency_p50_ms": float(np.percentile(a, 50)),
        "kaggle_device_batch1_latency_p95_ms": float(np.percentile(a, 95)),
        "kaggle_device_batch1_latency_p99_ms": float(np.percentile(a, 99)),
        "kaggle_device_batch1_latency_max_ms": float(np.max(a)),
        "kaggle_device_batch1_throughput_samples_s": float(1000.0 / np.mean(a))
        if np.mean(a) > 0
        else np.nan,
        "kaggle_device_batch1_deadline_miss_pct": float(np.mean(a > deadline_ms) * 100.0),
        "kaggle_latency_is_deployment_metric": False,
    }


def run_dir(output_root: Path, session: dict, context: int, fraction: float, subset_seed):
    ftag = (
        "all_channels"
        if fraction == 1.0
        else f"channels_{int(round(fraction * 100)):02d}pct"
    )
    stag = "none" if subset_seed is None else f"subsetseed_{subset_seed}"
    return (
        output_root
        / "runs"
        / session["subject"]
        / session["session"]
        / f"context_{context:02d}"
        / ftag
        / stag
    )


def run_signature(meta: dict, cfg: dict) -> dict:
    return {
        "protocol": meta.get("evaluation_protocol", DEFAULT_PROTOCOL),
        "context_bins": int(meta["context_bins"]),
        "channel_fraction": float(meta["channel_fraction"]),
        "subset_seed": meta.get("subset_seed"),
        "train_seed": int(cfg.get("train_seed", 42)),
        "max_epochs": int(cfg.get("max_epochs", 15)),
        "patience": int(cfg.get("patience", 3)),
        "batch_size": int(cfg.get("batch_size", 256)),
        "sizes": list(cfg.get("tcn_sizes", [32, 64, 64, 64])),
        "kernel": int(cfg.get("kernel_size", 3)),
        "dropout": float(cfg.get("dropout", 0.1)),
    }


def train_one(
    session: dict,
    context_bins: int,
    channel_fraction: float,
    subset_seed,
    output_root: str | Path,
    cfg: dict,
    device: torch.device,
    save_predictions: bool = True,
) -> dict:
    """Train one Phase-5 TCN-V1 ablation run."""
    output_root = Path(output_root)
    (output_root / "predictions").mkdir(parents=True, exist_ok=True)
    runmeta = {
        "subject": session["subject"],
        "session": session["session"],
        "context_bins": int(context_bins),
        "context_seconds": float(context_bins * BIN_SECONDS),
        "channel_fraction": float(channel_fraction),
        "subset_seed": subset_seed,
        "train_seed": int(cfg.get("train_seed", 42)),
        "model": "TCN-V1",
        "evaluation_protocol": cfg.get("protocol", DEFAULT_PROTOCOL),
    }
    rd = run_dir(output_root, session, context_bins, channel_fraction, subset_seed)
    rd.mkdir(parents=True, exist_ok=True)
    mp = rd / "metrics.json"
    predp = (
        output_root
        / "predictions"
        / (
            f"{session['subject']}__{session['session']}__ctx{context_bins}"
            f"__frac{int(round(channel_fraction * 100))}"
            f"__subset{subset_seed if subset_seed is not None else 'all'}.npz"
        )
    )
    sig = run_signature(runmeta, cfg)
    if mp.exists() and (not save_predictions or predp.exists()):
        try:
            cached = json.loads(mp.read_text())
            if cached.get("status") == "complete" and cached.get("run_signature") == sig:
                return cached
        except Exception:
            pass

    d = Path(session["path"])
    seed_everything(int(cfg.get("train_seed", 42)))
    Xtr = np.load(d / "X_train.npy", mmap_mode="r")
    Xv = np.load(d / "X_val.npy", mmap_mode="r")
    Xt = np.load(d / "X_test.npy", mmap_mode="r")
    Ytr = np.load(d / "Y_train.npy", mmap_mode="r")
    Yv = np.load(d / "Y_val.npy", mmap_mode="r")
    Yt = np.load(d / "Y_test.npy", mmap_mode="r")
    c = int(Xtr.shape[2])
    n_select = max(1, int(math.floor(c * float(channel_fraction) + 0.5)))
    if channel_fraction >= 0.999999:
        channels = np.arange(c, dtype=np.int64)
    else:
        rng = np.random.default_rng(int(subset_seed))
        channels = np.sort(rng.choice(c, size=n_select, replace=False)).astype(np.int64)
    if Xtr.shape[1] != 64 or Xv.shape[1] != 64 or Xt.shape[1] != 64:
        raise ValueError(f"Expected 64-bin Phase-2 arrays in {d}")
    if Ytr.shape != (len(Xtr), 2) or Yv.shape != (len(Xv), 2) or Yt.shape != (len(Xt), 2):
        raise ValueError(f"Target shape mismatch in {d}")
    if not (1 <= context_bins <= Xtr.shape[1]):
        raise ValueError("Invalid context")

    sizes = tuple(cfg.get("tcn_sizes", [32, 64, 64, 64]))
    model = TCNDecoder(
        len(channels),
        sizes=sizes,
        k=int(cfg.get("kernel_size", 3)),
        drop=float(cfg.get("dropout", 0.1)),
    ).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_param_bytes = sum(
        p.numel() * p.element_size() for p in model.parameters() if p.requires_grad
    )
    bs = int(cfg.get("batch_size", 256))
    nw = int(cfg.get("num_workers", 0))
    pin = device.type == "cuda"
    train_loader = make_array_loader(Xtr, Ytr, context_bins, channels, bs, True, nw, pin)
    val_loader = make_array_loader(Xv, Yv, context_bins, channels, bs, False, nw, pin)
    test_loader = make_array_loader(Xt, Yt, context_bins, channels, bs, False, nw, pin)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-3)),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    criterion = nn.MSELoss()
    best = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    start = time.perf_counter()
    best_ckpt = rd / "best_state.pt"
    max_epochs = int(cfg.get("max_epochs", 15))
    patience = int(cfg.get("patience", 3))
    min_delta = float(cfg.get("min_delta", 1e-7))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    for epoch in range(1, max_epochs + 1):
        e0 = time.perf_counter()
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            tr_sum += float(loss.detach().cpu()) * len(yb)
            tr_n += len(yb)
        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.inference_mode():
            for xb, yb in val_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                lv = criterion(model(xb), yb)
                va_sum += float(lv.cpu()) * len(yb)
                va_n += len(yb)
        tr_loss = tr_sum / max(tr_n, 1)
        va_loss = va_sum / max(va_n, 1)
        epoch_s = time.perf_counter() - e0
        history.append(
            {
                "epoch": epoch,
                "train_mse_normalized": tr_loss,
                "val_mse_normalized": va_loss,
                "epoch_seconds": epoch_s,
            }
        )
        if va_loss < best - min_delta:
            best = va_loss
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            stale += 1
            if stale >= patience:
                break
    if not best_ckpt.exists():
        raise RuntimeError("No best checkpoint was produced")
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    ytrue_norm, ypred_norm = _infer(model, test_loader, device)
    vel_mu = np.asarray(np.load(d / "velocity_mu.npy"), dtype=np.float32).reshape(2)
    vel_sigma = np.asarray(np.load(d / "velocity_sigma.npy"), dtype=np.float32).reshape(2)
    ytrue = _inverse_y(ytrue_norm, vel_mu, vel_sigma)
    ypred = _inverse_y(ypred_norm, vel_mu, vel_sigma)
    met = physical_metrics(ytrue, ypred)
    met.update(measure_forward_latency(model, context_bins, len(channels), device))
    meta_test = pd.read_csv(d / "metadata_test.csv")
    met.update(temporal_metrics(ytrue, ypred, meta_test))
    elapsed = time.perf_counter() - start
    record = {
        **runmeta,
        **met,
        "status": "complete",
        "run_signature": sig,
        "n_channels_original": c,
        "n_channels_used": int(len(channels)),
        "selected_channel_indices": channels.tolist(),
        "parameters": int(params),
        "parameter_mb_fp32": float(n_param_bytes / (1024 ** 2)),
        "best_epoch": int(best_epoch),
        "best_val_mse_normalized": float(best),
        "training_wall_seconds": float(elapsed),
        "epochs_completed": len(history),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "saved_checkpoint": str(best_ckpt),
        "prediction_file": str(predp) if save_predictions else None,
        "test_tuning_used": False,
        "input_note": (
            "Frozen Phase-2 64-bin representation; last context_bins ending at "
            "prediction time; no new normalization fit."
        ),
    }
    write_json(record, mp)
    pd.DataFrame(history).to_csv(rd / "training_history.csv", index=False)
    if save_predictions:
        np.savez_compressed(
            predp,
            y_true_physical=ytrue.astype(np.float32),
            y_pred_physical=ypred.astype(np.float32),
            y_true_normalized=ytrue_norm.astype(np.float32),
            y_pred_normalized=ypred_norm.astype(np.float32),
        )
    del model, train_loader, val_loader, test_loader
    del Xtr, Xv, Xt, Ytr, Yv, Yt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return record


def audit_session(session: dict) -> dict:
    """Validate shapes, finiteness, stats, metadata, and trial leakage."""
    d = Path(session["path"])
    row = {"subject": session["subject"], "session": session["session"], "path": str(d)}
    for split in ["train", "val", "test"]:
        X = np.load(d / f"X_{split}.npy", mmap_mode="r")
        Y = np.load(d / f"Y_{split}.npy", mmap_mode="r")
        row[f"n_{split}"] = int(len(X))
        row[f"X_{split}_shape"] = str(tuple(X.shape))
        row[f"Y_{split}_shape"] = str(tuple(Y.shape))
        row[f"X_{split}_finite_sample"] = bool(
            np.isfinite(np.asarray(X[: min(len(X), 4096)])).all()
        )
        row[f"Y_{split}_finite"] = bool(np.isfinite(np.asarray(Y)).all())
    mu = np.asarray(np.load(d / "neural_mu.npy"))
    sig = np.asarray(np.load(d / "neural_sigma.npy"))
    vmu = np.asarray(np.load(d / "velocity_mu.npy"))
    vsig = np.asarray(np.load(d / "velocity_sigma.npy"))
    row["channels"] = int(np.load(d / "X_train.npy", mmap_mode="r").shape[2])
    row["window_bins"] = int(np.load(d / "X_train.npy", mmap_mode="r").shape[1])
    row["neural_stats_shape_ok"] = bool(
        mu.shape == (row["channels"],)
        and sig.shape == (row["channels"],)
        and np.isfinite(mu).all()
        and np.isfinite(sig).all()
        and np.all(sig > 0)
    )
    row["velocity_stats_shape_ok"] = bool(
        vmu.shape == (2,)
        and vsig.shape == (2,)
        and np.isfinite(vmu).all()
        and np.isfinite(vsig).all()
        and np.all(vsig > 0)
    )
    mdfs = {s: pd.read_csv(d / f"metadata_{s}.csv") for s in ["train", "val", "test"]}
    for split in ["train", "val", "test"]:
        row[f"metadata_{split}_rows_match"] = bool(
            len(mdfs[split]) == len(np.load(d / f"Y_{split}.npy", mmap_mode="r"))
        )
    tc = "trial_id" if "trial_id" in mdfs["train"].columns else None
    row["trial_column"] = tc
    if tc is None:
        raise RuntimeError(f"No trial identifier in {d}/metadata_train.csv")
    sets = {s: set(mdfs[s][tc].astype(str)) for s in ["train", "val", "test"]}
    row["trial_leakage_ok"] = bool(
        not (
            sets["train"] & sets["val"]
            or sets["train"] & sets["test"]
            or sets["val"] & sets["test"]
        )
    )
    row["all_core_checks_pass"] = bool(
        row["window_bins"] == 64
        and row["neural_stats_shape_ok"]
        and row["velocity_stats_shape_ok"]
        and all(
            row[f"X_{s}_finite_sample"]
            and row[f"Y_{s}_finite"]
            and row[f"metadata_{s}_rows_match"]
            for s in ["train", "val", "test"]
        )
        and row["trial_leakage_ok"]
    )
    return row


def run_phase5(
    artifact_root: str | Path,
    output_root: str | Path,
    cfg: dict | None = None,
    device: str | None = None,
) -> dict:
    """Run all planned context and channel-subset ablations.

    This runs the expensive training loop. Do not call during documentation or
    test checks unless you intend to train new models.
    """
    cfg = cfg or {}
    output_root = Path(output_root)
    for sub in ["runs", "predictions", "tables", "figures"]:
        (output_root / sub).mkdir(parents=True, exist_ok=True)
    sessions = discover_sessions(artifact_root)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    audits = [audit_session(s) for s in sessions]
    pd.DataFrame(audits).to_csv(output_root / "tables" / "phase2_artifact_audit.csv", index=False)
    records = []
    contexts = cfg.get("context_bins", [16, 32, 64])
    for session in sessions:
        for ctx in contexts:
            records.append(
                train_one(
                    session,
                    ctx,
                    1.0,
                    None,
                    output_root,
                    cfg,
                    device_obj,
                    save_predictions=True,
                )
            )
    for session in sessions:
        for fraction in cfg.get("channel_fractions", [0.5, 0.25]):
            for seed in cfg.get("channel_subset_seeds", [42, 43, 44]):
                records.append(
                    train_one(
                        session,
                        64,
                        float(fraction),
                        int(seed),
                        output_root,
                        cfg,
                        device_obj,
                        save_predictions=True,
                    )
                )
    df = pd.DataFrame(records)
    df.to_csv(output_root / "tables" / "ablation_metrics.csv", index=False)
    return {"runs": len(records), "sessions": len(sessions), "output_root": str(output_root)}
