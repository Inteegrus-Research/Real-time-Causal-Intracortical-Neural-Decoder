# Stage 2 Build Report

Date: 2026-12-17. Scope: construct `public_repo/` from the audited project.
No original file was modified. No notebook was run. No model was trained. No
dataset was downloaded. No package was installed. No C++ was compiled. No
benchmark or hardware run was performed.

## 1. What was built

- Python package under `src/neural_decoder/` with modules for data loading,
  preprocessing, datasets, models, training, evaluation, analysis, deployment,
  streaming, and utilities.
- CLI scripts under `scripts/` for Phase 2, Phase 3/4, Phase 5, deployment
  export, artifact manifest build/verify, and streaming replay.
- Portable configuration in `configs/project_defaults.json`.
- Requirements in `requirements/base.txt` and `requirements/dev.txt`.
- Documentation in `README.md`, `docs/`, and subdirectory READMEs.
- Tests in `tests/`.
- Historical notebooks in `notebooks/`.
- Selected historical results in `results/` with a machine-readable manifest.
- Deployment artifacts and C++ source in `deployment/`.
- Preserved Stage-1 audit reports in `audit/`.
- Provenance and status files: this report, `IMPLEMENTATION_PROVENANCE.md`,
  `REPRODUCIBILITY_STATUS.md`, `STAGE2_HANDOVER.md`, and `LICENSING_NOTES.md`.

## 2. Checks actually run

All checks were read-only or inside `public_repo/`.

### 2.1 Python syntax parse

Command: `ast.parse` over `src/`, `scripts/`, and `tests/`.

Result: **0 syntax errors**.

### 2.2 Unit tests

Command:

```bash
cd public_repo
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Result: **37 tests run, 34 passed, 3 skipped**. The 3 skipped tests are the
PyTorch model tests because `torch` is not installed on this host. The skipped
tests cover TCN-V1 shape/parameter count, all neural model output shapes, and
TCN causality.

Covered and passed:

- package imports without PyTorch;
- configuration defaults, override, and path resolution;
- artifact discovery and session ordering;
- manifest build and SHA-256 verification;
- preprocessing rebinning, historical vs corrected scaling, velocity,
  trial split, short-trial drop, causal windows, train-only statistics;
- metric calculations, constant-prediction conventions, prediction-integrity
  guard, temporal metrics across trial boundaries;
- deployment stats shapes, golden normalization/denormalization, scaled-count
  range, numeric round trip;
- streaming protocol round trips and invalid packet rejection;
- repository safety: no personal/Kaggle paths in package/scripts, no
  credentials, historical CMake defect preserved, corrected CMake separate.

### 2.3 Artifact manifest verification

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json --root .
```

Result: **Artifact verification PASSED**.

Manifest: 144 entries covering `results/`, `deployment/`, `notebooks/`, and
`experiments/`. Each entry records relative path, size, SHA-256, type, phase,
provenance category, original source path, required flag, and redistribution
status.

### 2.4 Deployment golden check

Command: inline use of `neural_decoder.deployment.contract.verify_golden`.

Result:

- input normalization max abs error: `0.0`
- output denormalization max abs error: `3.725290298461914e-09`
- input scaled-count max: `0.009999989531934261`
- golden shapes: `[64,21]` input, `[1,2]` output

Written to `results/deployment/deployment_verification.json`.

### 2.5 Key hash comparisons against original files

Matched originals:

- all 3 notebooks;
- `results/tables/phase3_4/all_experiments.csv`;
- `results/tables/phase5/ablation_metrics.csv`;
- `deployment/models/tcn_v1.pt`.

### 2.6 Script help checks

`--help` worked for:

- `scripts/run_phase2_pipeline.py`
- `scripts/stream_sender.py`
- `scripts/benchmark_streaming.py`
- `scripts/verify_artifacts.py`

### 2.7 Original repo status

`git -C realtime-neural-decoder status --short` returned no output. Last commit
remains `c9183db Updated artifacts`.

## 3. What was not run or verified

- No notebook execution.
- No `pip install` or environment creation.
- No Phase-2 preprocessing run on raw NWB.
- No Phase-3/4 or Phase-5 training.
- No ONNX export or ONNX Runtime validation.
- No C++ compile, including the corrected CMake.
- No streaming replay or benchmark.
- No `scripts/build_artifact_manifest.py` execution; the manifest was built with
  the same package function and explicit provenance mappings.
- No manuscript edit or LaTeX build.
- No figure visual inspection.

## 4. Known build gaps

1. PyTorch is missing on the Stage-2 host, so model tests were skipped.
2. ONNX, ONNX Runtime, PyNWB, and pytest are missing on the Stage-2 host.
3. The package was not installed; tests used `PYTHONPATH=src`.
4. The corrected main-target CMake is reconstructed and uncompiled.
5. The large `stream_windows_counts.npy` golden file is omitted because of size
   and unresolved redistribution terms.
6. Licensing of model weights, golden vectors, and derived results remains
   unresolved. The repository is **not cleared for public release**.
