# Reproducibility Status

Date: 2026-12-17. This status distinguishes historical evidence from code that
was reconstructed but not run.

## Summary table

| Component | Historical evidence | New code status | Can reproduce now? |
|---|---|---|---|
| Phase 2 preprocessing | Notebook 01 has 50 executed cells with outputs; artifacts exist in parent project. | Reconstructed package/CLI; not run. | Needs DANDI 000404 download and a clean environment. |
| Phase 3/4 benchmark | 117/117 runs complete in parent bundle; selected tables copied; one run recomputed in Stage 1. | Reconstructed package/CLI; not run. | Needs Phase-2 artifacts and PyTorch (GPU recommended). |
| Phase 5 ablations | 117/117 runs complete; all 117 prediction NPZs recomputed in Stage 1. | Reconstructed package/CLI; not run. | Needs Phase-2 artifacts and PyTorch. |
| Deployment export | Historical PT/ONNX/stats/golden exist; golden check passed in Stage 2. | Reconstructed package/CLI; not run. | Needs torch, onnx, onnxruntime, and Phase-2/3-4 artifacts. |
| C++ streaming | Historical source and benchmark evidence exist. | Corrected CMake and package protocol; not compiled/run. | Needs ONNX Runtime, CMake, compiler, and omitted stream golden array. |
| Paper tables/figures | Selected tables/PDFs copied; Stage 1 found table values match sources for Tables 02/03/04/07/08; CIs differ for 05/06. | No paper-generation script included. | Not fully reproducible from this repo. |

## What is verified from historical artifacts

- Phase-3/4 `all_experiments.csv`: 117 rows, all complete.
- Phase-5: 117 prediction NPZs match `ablation_metrics.csv` within
  `1.5e-9` (r) and `4.8e-7` (MAE).
- `deployment/models/tcn_v1.pt` hash matches the original Phase-3/4
  `monk_j/session3` TCN-V1 checkpoint (`a5f730d7989a0237...`).
- Golden normalization matches with max abs error `0.0`; denormalization with
  `3.7e-9`.
- Phase-8 demo stream log matches stored reference predictions within `2.28e-8`.
- Local runtime and streaming benchmark JSON/log evidence exists in
  `results/streaming/system_benchmarks_20261010_121211/`.

## What is verified about the new repository

- Python syntax parse: 0 errors.
- Unit tests: 37 run, 34 passed, 3 skipped (PyTorch missing).
- Artifact manifest: 144 entries; SHA-256 verification passed.
- Key copied files match original hashes (notebooks, selected tables, PT model).
- Original repo Git status is clean.

## What is not verified

- The new package was not installed or executed end-to-end.
- The new Phase-2/3/4/5 scripts were not run.
- ONNX export and ONNX Runtime checks were not re-run.
- C++ was not compiled; the corrected CMake is unverified.
- Streaming was not re-run.
- Paper figures were not visually inspected.
- No full per-run recomputation of all 117 Phase-3/4 runs was done in Stage 2.
- The historical target-unit and count-scaling defects remain in the default
  pipeline behavior.

## Why some things cannot be reproduced from this repository alone

1. **Raw data:** DANDI 000404 is not included. Download it from DANDI.
2. **Large artifacts:** the 5.9 GB Phase-2 artifact bundle and 117 Phase-5
   prediction NPZs are not included.
3. **Dependencies:** no lockfile or wheelhouse is included; install from
   `requirements/base.txt`.
4. **C++ binary:** not included; build from source.
5. **Stream golden array:** `stream_windows_counts.npy` is omitted; regenerate
   with `scripts/export_deploy.py` using the Phase-2 and Phase-3/4 artifacts.
6. **Kaggle environment:** historical GPU, CUDA, and device state cannot be
   recreated exactly.
7. **Paper-generation script:** not included because its manifest contains
   stale absolute paths.

## Honest conclusion

The historical result bundle is traceable and internally consistent for the
checks done. The new repository gives a documented route to rerun the pipeline
after downloading the dataset and installing dependencies. It does **not** yet
provide a verified end-to-end rerun of the historical experiments.
