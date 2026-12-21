# Phase 5 — Ablation and Robustness Experiments

## Design

Only TCN-V1 is trained:

1. **Temporal context:** 16, 32, 64 bins (0.32, 0.64, 1.28 s) × 13 sessions = 39.
2. **Channel reduction:** fractions 50% and 25% × subset seeds 42, 43, 44 ×
   13 sessions = 78.

Total: 117 runs. Training seed is fixed at 42. Runs use the frozen Phase-2
windows; the last `context_bins` are used and no new normalization is fit.

## Historical result

- 117/117 runs complete; no failures.
- Context mean r / R²: 16 `0.6361 / 0.4510`, 32 `0.6497 / 0.4732`, 64
  `0.6602 / 0.4860`.
- Channel mean r / R²: 100% `0.6602 / 0.4860`, 50% `0.5520 / 0.3327`, 25%
  `0.4242 / 0.2086`.
- 16 vs 64 R² difference `-0.0349`, 95% CI `[-0.0531, -0.0186]`.
- Source: `results/tables/phase5/`.

## Statistics

- Session is the unit of analysis.
- Bootstrap CIs use 10,000 resamples.
- Paired comparisons use paired t and Wilcoxon tests; Cohen's dz is reported.
- Multiple-comparison correction is not applied in the main Phase-5 tables. A
  separate exploratory report applies Holm correction.
- Paper Tables 05/06 use t-based intervals from the paper script, which differ
  from the Phase-5 bootstrap intervals.

## Protocol name warning

The protocol string includes `subject_session_holdout`, but the code uses the
Phase-2 within-session trial splits. Do not describe Phase 5 as subject or
session holdout.

## Run

```bash
python scripts/run_phase5_ablations.py \
  --phase2-root data/artifacts \
  --output-root results/phase5_rerun
```

The runner is reconstructed and was not re-executed in Stage 2. It writes
per-run outputs, `ablation_metrics.csv`, and `phase2_artifact_audit.csv`. It does
not regenerate the historical bootstrap/paired statistics tables, matrices,
acceptance report, or figures; `neural_decoder.analysis.statistics` provides
helpers for those calculations.
