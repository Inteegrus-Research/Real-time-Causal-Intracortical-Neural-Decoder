# Stage 2 Handover

Date: 2026-12-17. Stage 2 is complete. Stage 3 was not started. Nothing was
published, pushed, or released.

## 1. Repository state

`public_repo/` is a clean, documented research repository with:

- package code under `src/neural_decoder/`;
- CLI scripts under `scripts/`;
- portable config under `configs/`;
- historical notebooks under `notebooks/`;
- selected historical results under `results/`;
- deployment artifacts and C++ source under `deployment/`;
- documentation under `docs/`;
- tests under `tests/`;
- Stage-1 audit reports preserved under `audit/`;
- provenance and status files at the root.

The original project and `realtime-neural-decoder/` were not modified. The
original repo Git status is clean at commit `c9183db`.

## 2. What was done

- Re-ran preflight checks: audit reports present, repo clean, no changes since
  Stage 1 except `.git` metadata, MIT code license found, dataset/derived
  redistribution unresolved.
- Extracted verified Phase-2, Phase-3/4, Phase-5, export, and streaming logic
  into a package.
- Added CLI wrappers and portable configuration.
- Added corrected main-target CMake and corrected deployment manifest as
  separate reconstructed files. Preserved the corrupted CMake and original
  manifest separately.
- Copied selected historical tables, summaries, figures, deployment artifacts,
  benchmark evidence, and notebooks.
- Excluded duplicates, caches, build trees, backup files, the 258-byte demo
  video, partial live runs, and the large 5.8 MB+ stream golden array.
- Built and verified a 144-entry artifact manifest.
- Wrote documentation, tests, and provenance/status reports.

## 3. Verification results

- Syntax parse: 0 errors.
- Unit tests: 37 run, 34 passed, 3 skipped (PyTorch missing).
- Manifest verification: PASSED.
- Golden input normalization max abs error: `0.0`.
- Golden output denormalization max abs error: `3.725290298461914e-09`.
- Key copied files match original SHA-256: all 3 notebooks,
  `all_experiments.csv`, `ablation_metrics.csv`, `tcn_v1.pt`.

## 4. Not done / not verified

- No dataset download, package install, notebook run, training, ONNX export,
  C++ compile, streaming run, or benchmark run.
- PyTorch/ONNX/ONNXRuntime/PyNWB tests not run. Model and export paths remain
  unverified in the new code.
- Corrected CMake was not compiled.
- Historical unit and count-scaling defects remain in default behavior.
- Model weights, golden vectors, and derived results have unresolved
  redistribution terms.

## 5. Exact commands for a future researcher

Set up:

```bash
cd public_repo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -e .
```

Download data:

```bash
dandi download -o data/raw/000404 DANDI:000404/0.230605.2024
```

Phase 2:

```bash
python scripts/run_phase2_pipeline.py \
  --raw-root data/raw/000404 \
  --artifact-root data/artifacts
```

Phase 3/4 full run:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_rerun
```

Phase 3/4 smoke run:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_smoke \
  --sessions sub-monk-j_ses-session3 \
  --models TCN-V1 "Mean Velocity"
```

Phase 5:

```bash
python scripts/run_phase5_ablations.py \
  --phase2-root data/artifacts \
  --output-root results/phase5_rerun
```

Deployment export:

```bash
python scripts/export_deploy.py \
  --run34-dir results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1 \
  --phase2-session-dir data/artifacts/monk_j/sub-monk-j_ses-session3 \
  --output-dir deployment
```

C++ build (not verified):

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

Streaming replay after regenerating stream golden arrays:

```bash
python scripts/stream_sender.py \
  --golden-dir deployment/golden \
  --results-dir results/phase8
```

Artifact verification and tests:

```bash
PYTHONPATH=src python3 scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json --root .
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## 6. Commands that are not yet safe or verified

Do not run these as if they were verified:

- `python scripts/run_phase2_pipeline.py ...` before installing `dandi`, `pynwb`,
  and `h5py`, and before reviewing the unit/scaling caveats.
- Full `scripts/run_phase3_4_benchmark.py` or
  `scripts/run_phase5_ablations.py` without a GPU budget and after deciding
  whether to fix units/count scaling first.
- `scripts/export_deploy.py` before installing `torch`, `onnx`, and
  `onnxruntime` and providing the Phase-2/3-4 artifacts.
- CMake builds before installing ONNX Runtime and checking the corrected CMake.
- Streaming scripts before regenerating `stream_windows_counts.npy` and building
  the C++ server.

## 7. Remaining gaps before public release

1. Resolve dataset and derived-artifact redistribution terms; see
   `LICENSING_NOTES.md`.
2. Decide how to handle mixed target units and historical count scaling.
3. Run a clean end-to-end smoke test in a fully installed environment.
4. Compile and test the C++ targets, including the corrected main-target CMake.
5. Re-run ONNX single-window golden check and streaming smoke test.
6. Correct manuscript TCN description and CI method in a future manuscript
   revision (not edited in Stage 2).
7. Add a verified paper-generation script if figure/table regeneration is
   required.

Do not start Stage 3 from this handover without user approval.
