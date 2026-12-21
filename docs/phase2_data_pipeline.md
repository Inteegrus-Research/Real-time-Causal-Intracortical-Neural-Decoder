# Phase 2 — Data Pipeline

## Source

Extracted from `notebooks/01_phase2_dandi_000404_data_pipeline.ipynb`, which
has saved outputs. The package keeps the same logic.

## Steps

1. Discover NWB files under the raw root.
2. Load `spike_counts`, `cursor`, `decoder_state`, `update_bmi`, `te_num`, and
   trials.
3. Build a 50 Hz target grid over the overlap of spike and cursor time ranges.
4. Rebin spike counts onto the target grid.
5. Interpolate cursor position onto the target grid.
6. Derive velocity from cursor position differences.
7. Apply `sqrt(max(count, 0))`.
8. Map trials to target-grid indices and drop trials with fewer than 64 samples.
9. Split trial IDs 70/15/15 with seed 42.
10. Compute train-only neural and velocity statistics.
11. Normalize neural and velocity arrays.
12. Build 64-bin causal windows ending at each target sample.
13. Save arrays, metadata, statistics, specification, and manifest.

## Output files per session

```text
artifacts/<subject>/<session>/
├── X_train.npy, X_val.npy, X_test.npy     # [N, 64, C] float32
├── Y_train.npy, Y_val.npy, Y_test.npy     # [N, 2] float32
├── metadata_train.csv, metadata_val.csv, metadata_test.csv
├── neural_mu.npy, neural_sigma.npy        # [C]
└── velocity_mu.npy, velocity_sigma.npy    # [2]
```

`metadata_*.csv` columns: `subject`, `session`, `trial_id`, `timestamp`,
`sample_index`.

## Known historical behavior

- `rebin_spike_counts` multiplies counts by `native_dt`. The result is about
  `true counts / native_rate`. This is the stored historical convention.
- The velocity target comes from cursor position differences, not the
  `decoder_state` velocity series.
- No raw unit conversion is done. `monk_g` is in `cm/s` and `monk_j` in `m/s`.
- `phase2_specification.json` records the historical `unit_policy`.

## Correction option

`--correct-count-scaling` sets `legacy_count_scaling=False`, which multiplies
the historical result by `native_rate`. This is a reconstructed correction and
was **not** validated against new data in Stage 2. It does not fix target units.
