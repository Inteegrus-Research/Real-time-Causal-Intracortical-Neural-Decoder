# Final Repository Summary

This file explains what a new researcher has in `public_repo/`, how the pieces
fit together, and what is still needed before relying on the results.

## 1. What the project studies

The project decodes 2-D cursor velocity from intracortical spike counts in DANDI
000404. It compares causal TCNs with several decoder baselines over 13 sessions
from two monkeys, studies causal context length and channel reduction, and
demonstrates a session-specific ONNX Runtime/C++ CPU streaming pipeline on one
session.

The scientific scope is limited and must stay limited:

- session-specific models, not cross-session or cross-subject transfer;
- offline decoding metrics from historical runs;
- one localhost CPU streaming stress test on one host;
- no clinical, implant, hardware-in-the-loop, or closed-loop validation.

## 2. What is in the repository

```text
public_repo/
├── README.md                     # main overview, status, commands, limitations
├── BUILD_REPORT.md               # Stage 2 build record
├── IMPLEMENTATION_PROVENANCE.md  # historical vs reconstructed mapping
├── REPRODUCIBILITY_STATUS.md     # what is and is not verified
├── STAGE2_HANDOVER.md            # Stage 2 handover
├── FINAL_VALIDATION_REPORT.md    # this Stage 3 review
├── RELEASE_CHECKLIST.md          # release gate checklist
├── FINAL_REPOSITORY_SUMMARY.md   # this guide
├── STAGE3_HANDOVER.md            # Stage 3 handover
├── LICENSE                       # MIT for code
├── CITATION.cff
├── LICENSING_NOTES.md
├── pyproject.toml
├── requirements/                 # base and dev lower-bound dependencies
├── configs/project_defaults.json # portable defaults
├── src/neural_decoder/           # package implementation
├── scripts/                      # CLI entry points and replay scripts
├── tests/                        # 37 unit/contract tests
├── docs/                         # detailed guides
├── notebooks/                    # 3 historical notebooks, byte-identical
├── experiments/                  # phase notes and archived historical scripts
├── results/                      # selected historical tables, figures, logs
├── deployment/                   # model, stats, golden tensors, C++ source
└── audit/                        # Stage 1 forensic audit reports
```

`public_repo/` is about 13 MB and contains no raw data. The 5.9 GB Phase-2
artifact bundle, 117 Phase-5 prediction NPZ files, 258-byte demo video, partial
live-run folders, and large `stream_windows_counts.npy` golden array are
intentionally excluded.

## 3. Important entry points

| Entry point | Purpose | Status |
|---|---|---|
| `scripts/run_phase2_pipeline.py` | NWB → Phase-2 artifacts | Reconstructed; not executed on real data |
| `scripts/run_phase3_4_benchmark.py` | 9 models × 13 sessions | Reconstructed; not executed |
| `scripts/run_phase5_ablations.py` | 117 TCN-V1 ablations | Reconstructed; not executed |
| `scripts/export_deploy.py` | Export PT/ONNX, stats, golden files | Reconstructed; dependencies missing |
| `scripts/verify_artifacts.py` | Check manifest hashes | Implemented; passes on current files |
| `scripts/build_artifact_manifest.py` | Rebuild manifest | Implemented |
| `scripts/stream_sender.py` | Historical UDP replay sender | Import/path updated; not run |
| `scripts/benchmark_streaming.py` | Historical C++/ONNX streaming benchmark | Default paths corrected in Stage 3; not run |
| `deployment/cpp/phase8/stream_server.cpp` | C++ UDP ONNX server | Historical source; not compiled |
| `deployment/cpp/src/main.cpp` | Golden/latency smoke target | Historical source; has known defect; not compiled |

## 4. How an independent researcher should proceed

### Step 1 — Read the status and limitations first

Read `README.md`, `FINAL_VALIDATION_REPORT.md`, `docs/limitations.md`, and
`LICENSING_NOTES.md`. Do not use pooled physical RMSE/MAE across subjects until
the mixed-unit issue is fixed.

### Step 2 — Set up a clean environment

```bash
cd public_repo
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements/base.txt
pip install -e .
```

The package was tested only with `PYTHONPATH=src` in Stage 3 because installing
packages was prohibited. Confirm the install before running the pipeline.

### Step 3 — Get DANDI 000404

```bash
dandi download -o data/raw/000404 DANDI:000404/0.230605.2024
```

Expected raw layout: `data/raw/000404/sub-<subject>/sub-<subject>_ses-<session>.nwb`.
The historical run uses 13 files: 9 `monk_g`, 4 `monk_j`. The loader also
searches the raw root directly and looks for `*.nwb` recursively.

### Step 4 — Run Phase 2

```bash
python scripts/run_phase2_pipeline.py \
  --raw-root data/raw/000404 \
  --artifact-root data/artifacts
```

The default keeps the historical count scaling and no unit conversion. Review
the scaling and unit warnings before using physical errors. The opt-in
`--correct-count-scaling` is reconstructed and not historically validated.

### Step 5 — Run Phase 3/4 benchmark

Full:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_rerun
```

Smoke run:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_smoke \
  --sessions sub-monk-j_ses-session3 \
  --models TCN-V1 "Mean Velocity"
```

The runner writes per-run outputs, `all_experiments.csv`, and `failures.csv`.
It does not regenerate the historical post-run controls, summary tables, or
paper artifacts.

### Step 6 — Run Phase 5 ablations

```bash
python scripts/run_phase5_ablations.py \
  --phase2-root data/artifacts \
  --output-root results/phase5_rerun
```

This trains 117 TCN-V1 variants. It writes `ablation_metrics.csv` and the
Phase-2 audit table, but not the historical bootstrap statistics tables,
matrices, acceptance report, or figures.

### Step 7 — Verify included evidence

```bash
python scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json \
  --root .
```

The manifest has 144 entries; every listed file has a recorded size and SHA-256.
It lists selected intermediate artifacts and historical evidence, not the full
raw dataset or excluded bundles.

### Step 8 — Deployment and streaming (optional, not verified end to end)

Export, after a Phase-3/4 rerun produces
`results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1`:

```bash
python scripts/export_deploy.py \
  --run34-dir results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1 \
  --phase2-session-dir data/artifacts/monk_j/sub-monk-j_ses-session3 \
  --output-dir deployment
```

This writes `deployment/models/`, `deployment/normalization/`, and
`deployment/golden/`. Using `--output-dir deployment` replaces the shipped
historical files.

Build the Phase-8 server:

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

The streaming scripts need `stream_windows_counts.npy`, which is omitted.
Regenerate it with the export script before streaming. The historical
`deployment/cpp/src/main.cpp` smoke target has an argument/path defect described
in `docs/deployment.md` and must not be treated as working without correction.

## 5. Experiment workflow summary

```text
DANDI 000404 NWB
  -> Phase 2: 50 Hz grid, rebinned counts, cursor interpolation,
              position-difference velocity, trial split, train-only z-score,
              64-bin causal windows
  -> Phase 3/4: 9 decoders × 13 sessions = 117 runs
  -> Phase 5: TCN-V1 context {16,32,64} and channels {50%,25%} = 117 runs
  -> Deployment: one session (monk_j/session3, 21 channels) -> PT/ONNX/stats/golden
  -> Phase 8: local UDP replay -> C++ ONNX Runtime server -> local timing logs
```

## 6. What is reproducible, conditionally reproducible, or evidence only

**Reproducible with current files and no dataset:**

- manifest hash/size verification;
- pure Python/NumPy unit tests (34 of 37; three need PyTorch);
- golden input normalization and output denormalization arithmetic.

**Conditionally reproducible after downloading DANDI 000404 and installing
dependencies:**

- Phase 2 artifacts from raw NWB;
- Phase 3/4 benchmark and Phase 5 ablations from generated artifacts;
- ONNX export and parity checks;
- corrected C++ Phase-8 build and streaming after regenerating golden arrays.

**Historical execution evidence only:**

- 117 Phase-3/4 results and controls;
- 117 Phase-5 results and statistics tables;
- deployment export bundled here;
- 30,000-cycle local CPU/ONNX streaming benchmark;
- paper figures and tables in `results/`.

**Not verified:**

- reconstructed package/CLI end-to-end execution;
- PyTorch model tests on this host;
- ONNX/ORT parity rerun;
- C++ compile and runtime;
- full 117-run reproduction;
- visual paper figure inspection.

## 7. Release status

Status is **D — NOT READY — LICENSING OR DATA REDISTRIBUTION ISSUES**.
Resolve licensing and the items in `RELEASE_CHECKLIST.md` before GitHub
publication. This repository was not published or pushed in Stage 3.
