"""Evaluation metrics and prediction-integrity guards.

Two correlation helpers are kept because historical phases used different
conventions for constant predictions:

* ``safe_r`` returns 0.0 when variance is zero (Phase 3/4 metrics).
* ``corr_safe`` returns NaN when variance is zero (Phase 5 physical metrics).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BIN_SECONDS = 0.02


class PredictionIntegrityError(RuntimeError):
    """Raised when predictions fail a validity check."""


def safe_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    da = a - a.mean()
    db = b - b.mean()
    den = np.sqrt(np.sum(da * da) * np.sum(db * db))
    return 0.0 if den <= 1e-12 else float(np.sum(da * db) / den)


def corr_safe(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def finite_mean(values) -> float:
    a = np.asarray(list(values) if not isinstance(values, np.ndarray) else values, dtype=float)
    a = a.reshape(-1)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) else float("nan")


def validate_xy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise PredictionIntegrityError(
            f"Shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )
    if y_true.ndim != 2 or y_true.shape[1] != 2:
        raise PredictionIntegrityError(f"Expected [N,2] arrays, got {y_true.shape}")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise PredictionIntegrityError("Non-finite target/prediction detected.")
    return y_true, y_pred


def prediction_integrity(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true, y_pred = validate_xy(y_true, y_pred)
    exact = bool(np.array_equal(y_true, y_pred))
    return {
        "prediction_exact_match": exact,
        "prediction_max_abs_diff": float(np.max(np.abs(y_true - y_pred))),
        "prediction_mean_abs_diff": float(np.mean(np.abs(y_true - y_pred))),
    }


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def _r2(a: np.ndarray, b: np.ndarray) -> float:
    ss_tot = float(np.sum((a - np.mean(a)) ** 2))
    ss_res = float(np.sum((a - b) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> dict:
    """Historical Phase 3/4 metric dictionary for normalized or physical arrays."""
    y_true, y_pred = validate_xy(y_true, y_pred)
    out = {}
    for j, axis in enumerate(["vx", "vy"]):
        out[f"{prefix}_mae_{axis}"] = _mae(y_true[:, j], y_pred[:, j])
        out[f"{prefix}_rmse_{axis}"] = float(np.sqrt(_mse(y_true[:, j], y_pred[:, j])))
        out[f"{prefix}_mse_{axis}"] = _mse(y_true[:, j], y_pred[:, j])
        out[f"{prefix}_r_{axis}"] = safe_r(y_true[:, j], y_pred[:, j])
        out[f"{prefix}_r2_{axis}"] = _r2(y_true[:, j], y_pred[:, j])
    out[f"{prefix}_mae_mean"] = _mae(y_true, y_pred)
    out[f"{prefix}_rmse_mean"] = float(
        np.sqrt(_mse(y_true.reshape(-1), y_pred.reshape(-1)))
    )
    out[f"{prefix}_mse_mean"] = _mse(y_true.reshape(-1), y_pred.reshape(-1))
    out[f"{prefix}_r_mean"] = float(
        np.mean([out[f"{prefix}_r_vx"], out[f"{prefix}_r_vy"]])
    )
    out[f"{prefix}_r2_mean"] = float(
        np.mean([out[f"{prefix}_r2_vx"], out[f"{prefix}_r2_vy"]])
    )
    vector_error = np.linalg.norm(y_true - y_pred, axis=1)
    out[f"{prefix}_vector_mae"] = float(vector_error.mean())
    out[f"{prefix}_vector_rmse"] = float(np.sqrt(np.mean(vector_error ** 2)))
    return out


def inv_y(y_norm: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    y_norm = np.asarray(y_norm, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64).reshape(1, 2)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(1, 2)
    return y_norm * sigma + mu


def physical_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Phase-5 physical metric dictionary (includes vector and direction metrics)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 2:
        raise ValueError(f"Expected matching [N,2] arrays, got {y.shape}, {p.shape}")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Non-finite target/prediction")
    e = p - y
    out = {
        "n_test": int(len(y)),
        "mse_all": float(np.mean(e ** 2)),
        "mae_all": float(np.mean(np.abs(e))),
        "rmse_all": float(np.sqrt(np.mean(e ** 2))),
        "bias_all": float(np.mean(e)),
    }
    rs, r2s, maes, rmses, nrmses, evs = [], [], [], [], [], []
    for j, axis in enumerate(["vx", "vy"]):
        yt = y[:, j]
        yp = p[:, j]
        err = yp - yt
        ss_tot = np.sum((yt - yt.mean()) ** 2)
        r2 = 1 - np.sum(err ** 2) / ss_tot if ss_tot > 1e-12 else np.nan
        var_y = float(np.var(yt))
        var_err = float(np.var(err))
        ev = 1 - var_err / var_y if var_y > 1e-12 else np.nan
        r = corr_safe(yt, yp)
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        std = float(np.std(yt))
        nrmse = rmse / std if std > 1e-12 else np.nan
        out.update(
            {
                f"r_{axis}": r,
                f"r2_{axis}": float(r2),
                f"mae_{axis}": mae,
                f"rmse_{axis}": rmse,
                f"mse_{axis}": float(np.mean(err ** 2)),
                f"bias_{axis}": float(np.mean(err)),
                f"nrmse_{axis}": nrmse,
                f"explained_variance_{axis}": float(ev),
            }
        )
        rs.append(r)
        r2s.append(r2)
        maes.append(mae)
        rmses.append(rmse)
        nrmses.append(nrmse)
        evs.append(ev)
    out.update(
        {
            "r_mean": finite_mean(rs),
            "r2_mean": finite_mean(r2s),
            "mae_mean": finite_mean(maes),
            "rmse_mean": finite_mean(rmses),
            "nrmse_mean": finite_mean(nrmses),
            "explained_variance_mean": finite_mean(evs),
        }
    )
    mag_y = np.linalg.norm(y, axis=1)
    mag_p = np.linalg.norm(p, axis=1)
    out["velocity_magnitude_mae"] = float(np.mean(np.abs(mag_p - mag_y)))
    denom = mag_y * mag_p
    valid = denom > 1e-9
    if valid.any():
        cos = np.clip(np.sum(y[valid] * p[valid], axis=1) / denom[valid], -1, 1)
        out["direction_cosine_mean"] = float(np.mean(cos))
        out["direction_angle_deg_mean"] = float(np.degrees(np.arccos(cos)).mean())
    else:
        out["direction_cosine_mean"] = float("nan")
        out["direction_angle_deg_mean"] = float("nan")
    out["sign_agreement_elementwise"] = float(np.mean(np.sign(y) == np.sign(p)))
    out["prediction_target_exact_match"] = bool(np.array_equal(y, p))
    out["prediction_max_abs_error"] = float(np.max(np.abs(e))) if e.size else 0.0
    return out


def _trial_col(df: pd.DataFrame) -> str | None:
    prefs = ["trial_id", "trial", "trial_idx", "trial_index", "trial_number"]
    lower = {c.lower(): c for c in df.columns}
    for p in prefs:
        if p in lower:
            return lower[p]
    cols = [c for c in df.columns if "trial" in c.lower()]
    return cols[0] if cols else None


def _time_col(df: pd.DataFrame) -> str | None:
    prefs = ["bin_index", "sample_index", "time_bin", "time_s", "timestamp", "time", "window_end", "t"]
    lower = {c.lower(): c for c in df.columns}
    for p in prefs:
        if p in lower:
            return lower[p]
    for c in df.columns:
        cl = c.lower()
        if ("time" in cl or "timestamp" in cl or "bin" in cl or "sample" in cl) and "trial" not in cl:
            return c
    return None


def temporal_metrics(y_true: np.ndarray, y_pred: np.ndarray, meta: pd.DataFrame) -> dict:
    """Within-trial smoothness and lag-1 statistics; never crosses trial boundaries."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_pred, dtype=np.float64)
    tc = _trial_col(meta)
    empty = {
        "temporal_trial_groups": 0,
        "pred_accel_rms": np.nan,
        "true_accel_rms": np.nan,
        "pred_jerk_rms": np.nan,
        "true_jerk_rms": np.nan,
        "pred_tv_per_step": np.nan,
        "true_tv_per_step": np.nan,
        "lag1_target_r": np.nan,
    }
    if tc is None or len(meta) != len(y):
        return empty
    tc_vals = meta[tc].astype(str).to_numpy()
    tcol = _time_col(meta)
    pred_acc, true_acc, pred_jerk, true_jerk, pred_tv, true_tv, lagp, lagt = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    groups = 0
    for tr in pd.unique(tc_vals):
        idx = np.flatnonzero(tc_vals == tr)
        if len(idx) < 2:
            continue
        if tcol is not None:
            try:
                ord_idx = np.argsort(
                    pd.to_numeric(meta.iloc[idx][tcol], errors="coerce").to_numpy(),
                    kind="stable",
                )
                idx = idx[ord_idx]
            except Exception:
                pass
        yy = y[idx]
        pp = p[idx]
        groups += 1
        dy = np.diff(yy, axis=0)
        dp = np.diff(pp, axis=0)
        true_tv.extend(np.linalg.norm(dy, axis=1).tolist())
        pred_tv.extend(np.linalg.norm(dp, axis=1).tolist())
        true_acc.extend((dy / BIN_SECONDS).reshape(-1).tolist())
        pred_acc.extend((dp / BIN_SECONDS).reshape(-1).tolist())
        if len(idx) >= 3:
            d2y = np.diff(yy, n=2, axis=0) / (BIN_SECONDS ** 2)
            d2p = np.diff(pp, n=2, axis=0) / (BIN_SECONDS ** 2)
            true_jerk.extend(d2y.reshape(-1).tolist())
            pred_jerk.extend(d2p.reshape(-1).tolist())
        lagt.extend(corr_safe(yy[:-1, j], yy[1:, j]) for j in range(2))
        lagp.extend(corr_safe(pp[:-1, j], pp[1:, j]) for j in range(2))

    def rms(v):
        return float(np.sqrt(np.mean(np.square(v)))) if len(v) else np.nan

    return {
        "temporal_trial_groups": int(groups),
        "pred_accel_rms": rms(pred_acc),
        "true_accel_rms": rms(true_acc),
        "pred_jerk_rms": rms(pred_jerk),
        "true_jerk_rms": rms(true_jerk),
        "pred_tv_per_step": float(np.mean(pred_tv)) if pred_tv else np.nan,
        "true_tv_per_step": float(np.mean(true_tv)) if true_tv else np.nan,
        "lag1_target_r_mean": finite_mean(lagt),
        "lag1_prediction_r_mean": finite_mean(lagp),
    }
