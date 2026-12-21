"""Session-level bootstrap confidence intervals and paired comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from neural_decoder.evaluation.metrics import corr_safe, finite_mean, physical_metrics, temporal_metrics

BOOTSTRAP_REPS = 10000


def summarize_ci(values, seed: int = 42, reps: int = BOOTSTRAP_REPS) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {
            "n_sessions": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
        }
    rng = np.random.default_rng(seed)
    boots = np.empty(reps, dtype=float)
    for i in range(reps):
        boots[i] = np.mean(rng.choice(v, size=len(v), replace=True))
    return {
        "n_sessions": int(len(v)),
        "mean": float(np.mean(v)),
        "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
        "ci95_low": float(np.quantile(boots, 0.025)),
        "ci95_high": float(np.quantile(boots, 0.975)),
    }


def paired_comparison(
    df: pd.DataFrame,
    metric: str,
    condition_col: str,
    ref,
    candidate,
    group_cols: tuple[str, ...] = ("subject", "session"),
    seed: int = 42,
    reps: int = BOOTSTRAP_REPS,
) -> dict:
    """Collapse repeat draws within session, then compare paired sessions."""
    try:
        amask = df[condition_col] == ref
        bmask = df[condition_col] == candidate
    except Exception:
        amask = df[condition_col].astype(str) == str(ref)
        bmask = df[condition_col].astype(str) == str(candidate)
    a = df[amask].groupby(list(group_cols), dropna=False)[metric].mean()
    b = df[bmask].groupby(list(group_cols), dropna=False)[metric].mean()
    both = pd.concat([a.rename("ref"), b.rename("candidate")], axis=1).dropna()
    diff = (both["candidate"] - both["ref"]).to_numpy(dtype=float)
    rec = {
        "metric": metric,
        "reference": str(ref),
        "candidate": str(candidate),
        "n_paired_sessions": int(len(diff)),
        "reference_mean": float(both["ref"].mean()) if len(diff) else np.nan,
        "candidate_mean": float(both["candidate"].mean()) if len(diff) else np.nan,
        "mean_difference_candidate_minus_reference": float(np.mean(diff)) if len(diff) else np.nan,
        "difference_ci95_low": np.nan,
        "difference_ci95_high": np.nan,
        "paired_t_p": np.nan,
        "wilcoxon_p": np.nan,
        "cohens_dz": np.nan,
    }
    if len(diff):
        ci = summarize_ci(diff, seed=seed, reps=reps)
        rec["difference_ci95_low"] = ci["ci95_low"]
        rec["difference_ci95_high"] = ci["ci95_high"]
        sd = np.std(diff, ddof=1)
        rec["cohens_dz"] = float(np.mean(diff) / sd) if len(diff) > 1 and sd > 1e-12 else np.nan
        try:
            from scipy.stats import ttest_rel, wilcoxon

            if len(diff) >= 2 and sd > 1e-12:
                rec["paired_t_p"] = float(
                    ttest_rel(both["candidate"], both["ref"], nan_policy="omit").pvalue
                )
            if len(diff) >= 2 and np.any(np.abs(diff) > 1e-12):
                rec["wilcoxon_p"] = float(wilcoxon(diff).pvalue)
        except Exception:
            pass
    return rec


__all__ = [
    "BOOTSTRAP_REPS",
    "corr_safe",
    "finite_mean",
    "paired_comparison",
    "physical_metrics",
    "summarize_ci",
    "temporal_metrics",
]
