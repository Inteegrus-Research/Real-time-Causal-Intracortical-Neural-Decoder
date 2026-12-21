# Architecture

## Data flow

```text
DANDI 000404 NWB
  └─ neural_decoder.data.nwb.load_native_session
       └─ preprocessing.signals.process_session
            ├─ rebin_spike_counts (default: historical scaling)
            ├─ resample_cursor
            ├─ position_to_velocity
            └─ sqrt -> train-only z-score
                 └─ preprocessing.signals.create_trial_windows
                      └─ X_*.npy, Y_*.npy, metadata_*.csv, stats
```

## Package layout

| Module | Responsibility |
|---|---|
| `src/neural_decoder/config.py` | Load JSON defaults and resolve portable paths. |
| `data/nwb.py` | DANDI download command, NWB discovery, native session loading. |
| `preprocessing/signals.py` | Rebinning, resampling, velocity, stats, windows. |
| `preprocessing/pipeline.py` | Write per-session Phase-2 artifacts. |
| `datasets/phase2.py` | Discover and validate frozen Phase-2 sessions. |
| `models/tcn.py` | Causal TCN blocks and TCN-V1. |
| `models/baselines.py` | MLP, GRU, LSTM, Transformer, TCN-Attention, Ridge. |
| `training/dataset.py` | PyTorch window datasets and loaders. |
| `training/loop.py` | Training, prediction, latency, ridge helpers. |
| `training/benchmark.py` | Phase 3/4 9-model benchmark runner. |
| `evaluation/metrics.py` | Metrics and prediction-integrity guards. |
| `analysis/statistics.py` | Bootstrap CIs and paired comparisons. |
| `analysis/phase5.py` | Phase-5 context/channel ablation training. |
| `src/neural_decoder/deployment/contract.py` | Tensor contract and golden checks. |
| `src/neural_decoder/deployment/export.py` | PT/ONNX export and parity checks. |
| `streaming/protocol.py` | Phase-8 UDP packet protocol. |
| `utils/io.py` | JSON and SHA-256 helpers. |
| `utils/manifest.py` | Artifact manifest build and verification. |

## Causality and splits

- A window ends at the prediction sample. It never includes future samples.
- Windows never cross trial boundaries.
- Train/validation/test splits are disjoint by trial ID.
- Normalization statistics use train trials only.
- TCN convolution is causal via left-only padding and `Chomp1d`.
- The Transformer competitors use an upper-triangular causal mask.

## Important historical behavior kept by default

1. `rebin_spike_counts(..., legacy_count_scaling=True)` keeps the historical
   scaled-count convention.
2. The target velocity is derived from cursor position differences.
3. No raw target unit conversion is applied in Phase 2.
4. `safe_r` maps zero-variance predictions to `0.0` in Phase 3/4 metrics.

Corrections are opt-in or documented separately. They are not used to alter
historical result files.
