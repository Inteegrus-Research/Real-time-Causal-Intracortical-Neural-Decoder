# Reproducing Experiments

This guide separates commands that are **available** from commands that are
**verified**. Stage 2 did not run the expensive pipeline.

## 1. Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -e .
```

## 2. Dataset

```bash
dandi download -o data/raw/000404 DANDI:000404/0.230605.2024
```

## 3. Phase 2 preprocessing

```bash
python scripts/run_phase2_pipeline.py \
  --raw-root data/raw/000404 \
  --artifact-root data/artifacts
```

Output: `data/artifacts/<subject>/<session>/` with the 13 required files plus
`phase2_specification.json` and `session_manifest.csv`.

**Status:** code reconstructed from the Phase-2 notebook; not re-executed in
Stage 2. The historical default keeps the known count scaling and no unit
conversion.

## 4. Phase 3/4 benchmark

Full run (117 models):

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_rerun
```

Small smoke run:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_smoke \
  --sessions sub-monk-j_ses-session3 \
  --models TCN-V1 Mean\ Velocity
```

**Status:** code reconstructed from the Phase-3/4 notebook; not re-executed in
Stage 2.

## 5. Phase 5 ablations

```bash
python scripts/run_phase5_ablations.py \
  --phase2-root data/artifacts \
  --output-root results/phase5_rerun
```

**Status:** code reconstructed from the original Phase-5 script; not
re-executed in Stage 2. It trains 117 TCN-V1 variants.

## 6. Deployment export

```bash
python scripts/export_deploy.py \
  --run34-dir results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1 \
  --phase2-session-dir data/artifacts/monk_j/sub-monk-j_ses-session3 \
  --output-dir deployment
```

Use `--skip-stream-arrays` to avoid writing the large
`stream_windows_counts.npy` file. Using `--output-dir deployment` replaces the
shipped historical files; use a separate directory if you need to keep them.
**Status:** reconstructed; requires torch, onnx, and onnxruntime; not run in
Stage 2.

## 7. C++ build and streaming (optional)

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

Then:

```bash
python scripts/stream_sender.py \
  --golden-dir deployment/golden \
  --results-dir results/phase8
```

**Status:** not compiled or run in Stage 2. The large stream golden array is
not included; regenerate it first.

## 8. Artifact verification

```bash
python scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json \
  --root .
```

**Status:** implemented and safe to run; see `BUILD_REPORT.md` for the last
check result.

## What is not reproducible from this repository alone

- Raw NWB files are not included.
- The 5.9 GB Phase-2 artifact bundle and 117 Phase-5 prediction NPZs are not
  included.
- The legacy paper-generation script is not included because its manifest uses
  stale absolute paths.
- The original Kaggle GPU state cannot be recreated exactly.
- The historical C++ binary is not included.
