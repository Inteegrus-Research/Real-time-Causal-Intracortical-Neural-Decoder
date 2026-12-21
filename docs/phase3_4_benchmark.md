# Phase 3/4 — Continuous Decoder Benchmark

## Historical result

- 13 sessions × 9 models = 117 runs.
- Protocol: `phase3_4_final_v3_integrity_controls`.
- All 117 runs are marked complete in the historical bundle.
- No run has exact target/prediction match.
- Acceptance report: `PASS` (historical).
- Source: `results/tables/phase3_4/`.

## Models

`Mean Velocity`, `Ridge`, `MLP`, `GRU`, `LSTM`, `TCN-Small`, `TCN-V1`,
`Causal Transformer`, `TCN-Attention`.

## Protocol

- Load frozen Phase-2 windows. The test target is loaded independently from
  `Y_test.npy`.
- `predict()` returns predictions only.
- Mean Velocity predicts the training mean.
- Ridge uses the last 16 bins, alpha 1.0.
- Neural models train with AdamW, learning rate `1e-3`, weight decay `1e-4`,
  batch size 256, max 15 epochs, early stopping patience 3, gradient clip 1.0.
- Checkpoint selection uses validation MSE.
- Test predictions are checked for shape, finiteness, and exact match.
- Physical metrics reverse the velocity normalization.
- Device and CPU latency are measured per model.

## Controls in the historical bundle

- Persistence baseline and target smoothness: `monk_j/session3`.
- Shuffled-input control: `monk_j/session3`, TCN-V1, 3 repeats.
- These controls cover one session and one model; they are not a benchmark-wide
  control.

## Metric caveats

- Mean Velocity has zero prediction variance. `safe_r` returns `0.0` in the raw
  Phase-3/4 CSV. Pearson r is mathematically undefined; the manuscript reports
  N/A.
- Physical RMSE/MAE mix subject units. Use `r`, `R²`, or normalized metrics for
  cross-subject comparisons until units are fixed.

## Run

See `docs/reproducing_experiments.md`. The new runner is reconstructed and was
not re-executed in Stage 2.

The runner writes per-run folders, `all_experiments.csv`, and `failures.csv`.
It does not regenerate the historical post-run summary tables, persistence and
shuffled-input controls, prediction-integrity audit table, acceptance report,
or figures.
