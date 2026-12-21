# Real-Time Causal Intracortical Neural Decoder

A research repository for session-specific decoding of 2-D cursor velocity from
intracortical spike counts on DANDI 000404, with an offline benchmark, a
robustness/ablation study, and a local CPU streaming demonstration.

> **Status:** this is a Stage-2 reconstruction and packaging of an existing
> research project. The historical results and selected evidence are included.
> The new Python package and scripts were extracted from historical notebooks
> and scripts, but they were **not re-executed** during Stage 2. Read
> `REPRODUCIBILITY_STATUS.md` and `audit/` before relying on any number.

---

## 1. Scientific motivation

Continuous intracortical brain-computer interfaces need decoders that use only
past neural activity (causal processing), run with low latency, and generalize
honestly across sessions. This project studies an accuracy-latency trade-off for
causal temporal convolutional networks (TCNs) and several alternative decoders
on public non-human primate recordings.

## 2. Research objectives

1. Build a reproducible 50 Hz causal window representation from DANDI 000404.
2. Compare 9 decoder families across 13 recording sessions.
3. Test whether causal temporal context length and channel count change offline
   decoding performance.
4. Evaluate a deployed TCN-V1 model under controlled CPU inference and local
   UDP replay.
5. Keep claims limited to the evidence that supports them.

## 3. Dataset and experimental scope

- **Dataset:** DANDI 000404, version `0.230605.2024`.
- **Subjects:** two monkeys (`monk_g`: 9 sessions, 60 Hz native; `monk_j`:
  4 sessions, 200 Hz native).
- **Sessions:** 13 total; 20 to 151 neural channels per session.
- **Target:** 2-D cursor velocity `[vx, vy]` at 50 Hz (20 ms bins).
- **Input window:** 64 causal bins (1.28 s) ending at the prediction time.
- **Splits:** within-session, trial-disjoint 70/15/15 train/val/test, seed 42.
- **Benchmark:** 13 sessions × 9 decoder families = 117 runs.
- **Phase 5 ablations:** 39 context runs (3 context lengths × 13 sessions) plus
  78 channel-subset runs (2 fractions × 3 subset seeds × 13 sessions) = 117 runs.

The dataset is **not** included. Download it through the official DANDI
distribution and see `docs/dataset_setup.md`.

## 4. Scientific pipeline overview

```text
DANDI 000404 NWB files
        |
        v
Phase 2: rebin spikes, resample cursor, derive velocity,
         split whole trials, fit train-only normalization,
         build 64-bin causal windows
        |
        +--> Phase 3/4: 9 decoders × 13 sessions = 117 runs
        |       metrics, prediction-integrity audit, controls
        |
        +--> Phase 5: TCN-V1 context {16,32,64} and channel {50%,25%} ablations
        |       117 runs, session-level statistics
        |
        +--> Deployment: TCN-V1 for monk_j/session3 -> PT + ONNX + golden vectors
                |
                v
           Phase 8: C++ ONNX Runtime UDP server + local benchmark
```

## 5. Repository structure

```text
public_repo/
├── README.md
├── CITATION.cff
├── LICENSE
├── pyproject.toml
├── requirements/
├── configs/                     # portable defaults
├── src/neural_decoder/          # package: data, preprocessing, models, training,
│                                # evaluation, analysis, deployment, streaming, utils
├── scripts/                     # command-line entry points
├── notebooks/                   # historical notebooks (read-only records)
├── experiments/                 # phase notes and archived original scripts
├── results/                     # selected historical tables, figures, summaries
│   ├── manifests/               # artifact manifest and explanation
│   ├── tables/
│   ├── figures/
│   ├── summaries/
│   ├── streaming/
│   └── deployment/
├── deployment/                  # model, normalization stats, golden vectors, C++ source
│   ├── models/
│   ├── normalization/
│   ├── golden/
│   └── cpp/
├── docs/                        # detailed guides
├── tests/                       # offline contract and unit tests
├── audit/                       # Stage-1 forensic audit reports
├── BUILD_REPORT.md
├── IMPLEMENTATION_PROVENANCE.md
├── REPRODUCIBILITY_STATUS.md
└── STAGE2_HANDOVER.md
```

## 6. Main methods and implemented models

Models in `src/neural_decoder/models/`:

| Model | Role |
|---|---|
| Mean Velocity | constant training-mean baseline |
| Ridge | linear temporal baseline (16 history bins, alpha 1.0) |
| MLP | non-temporal neural baseline |
| GRU / LSTM | recurrent baselines |
| TCN-Small | lightweight causal TCN |
| TCN-V1 | primary causal TCN (4 residual blocks, sizes 32/64/64/64, dilations 1/2/4/8) |
| Causal Transformer | causal attention competitor |
| TCN-Attention | TCN + causal attention competitor |

TCN-V1 has 76,066 parameters for 21 channels and a 61-bin receptive field.
The implementation keeps the historical code behavior, including:
- causal convolution (`Chomp1d`) for TCN blocks;
- trial-safe windows (no window crosses a trial boundary);
- train-only normalization;
- position-difference velocity target (not the NWB `decoder_state` velocity).

Known defects are documented, not silently fixed. See `docs/limitations.md`.

## 7. Environment setup

The historical Kaggle environment used Python 3.12 and PyTorch 2.10 with CUDA.
The local host used for the historical runtime benchmark had Python 3.11.14,
PyTorch 2.14.1+cpu, and ONNX Runtime 1.30.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -e .
```

`requirements/base.txt` lists lower bounds; it is not a lockfile. Stage 2 did
not install dependencies. See `docs/environment_setup.md`.

## 8. Dataset acquisition and configuration

```bash
# Official DANDI CLI (manual user action; not run during Stage 2)
dandi download -o data/raw/000404 DANDI:000404/0.230605.2024
```

Expected layout:

```text
data/raw/000404/
└── sub-<subject>/
    └── sub-<subject>_ses-<session>.nwb
```

Set paths in `configs/project_defaults.json` or pass CLI flags. See
`docs/dataset_setup.md` for the expected NWB interfaces and metadata.

## 9. Preprocessing instructions

```bash
python scripts/run_phase2_pipeline.py \
  --raw-root data/raw/000404 \
  --artifact-root data/artifacts
```

Outputs per session: `X_train/val/test.npy`, `Y_train/val/test.npy`,
`metadata_*.csv`, `neural_mu/sigma.npy`, `velocity_mu/sigma.npy`, plus
`phase2_specification.json` and `session_manifest.csv`.

The default preserves the historical count scaling. `--correct-count-scaling`
uses a reconstructed corrected scaling and is **not** the historical behavior.

## 10. Training instructions

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root data/artifacts \
  --output-root results/phase3_4_rerun
```

This trains up to 117 models. It uses the configured device (CUDA if available,
otherwise CPU). Use `--sessions` or `--models` for a small smoke run. The
historical runs were produced with Kaggle GPUs; local CPU training was not run
during Stage 2.

## 11. Evaluation instructions

The benchmark script computes normalized and physical metrics, prediction
integrity checks, latency, and saved arrays. To recompute metrics from saved
predictions, use `neural_decoder.evaluation.metrics` or the historical tables.
See `docs/phase3_4_benchmark.md`.

## 12. Phase 5 experiment instructions

```bash
python scripts/run_phase5_ablations.py \
  --phase2-root data/artifacts \
  --output-root results/phase5_rerun
```

This trains 117 TCN-V1 variants: contexts 16/32/64 bins and channel fractions
50%/25% with subset seeds 42/43/44. It is expensive. Stage 2 did not run it.

## 13. Result and figure generation instructions

Selected historical tables and figures are under `results/`. The original
paper-generation script (`create_paper_artifacts.py`) is not included because
its manifest contains stale absolute paths. To inspect or verify included
artifacts:

```bash
python scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json \
  --root .
```

Figure regeneration is not provided as a verified command in Stage 2. The
paper figure PDFs are included as historical evidence.

## 14. Optional deployment and streaming instructions

Export (requires `torch`, `onnx`, `onnxruntime`):

```bash
python scripts/export_deploy.py \
  --run34-dir results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1 \
  --phase2-session-dir data/artifacts/monk_j/sub-monk-j_ses-session3 \
  --output-dir deployment
```

This writes `deployment/models/`, `deployment/normalization/`, and
`deployment/golden/`. Using `--output-dir deployment` replaces the shipped
historical deployment files; use a separate directory if you need to keep
them unchanged.

Build C++ (not run during Stage 2):

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

Streaming replay (requires the large `stream_windows_counts.npy` golden array,
which is omitted from this repository):

```bash
python scripts/stream_sender.py \
  --golden-dir deployment/golden \
  --results-dir results/phase8
```

See `docs/deployment.md` and `docs/phase8_streaming.md`.

## 15. Historical benchmark results with traceable sources

These numbers come from the included historical artifacts. They were not
recomputed in Stage 2 unless stated.

- **Phase 3/4:** 117/117 runs complete; no exact target copying. Source:
  `results/tables/phase3_4/all_experiments.csv`,
  `results/tables/phase3_4/final_acceptance.json`,
  `results/tables/phase3_4/prediction_integrity_audit.csv`.
- **Mean Velocity baseline:** constant predictions; Pearson r is undefined
  (reported N/A in the manuscript). Source:
  `results/summaries/MEAN_VELOCITY_DIAGNOSIS.md`.
- **Persistence control (`monk_j/session3`, TCN-V1):** persistence physical
  `r = 0.9858`; shuffled-input `r = 0.4829`, `R² = -0.0068`. Source:
  `results/tables/phase3_4/persistence_smoothness_audit.json`,
  `results/tables/phase3_4/shuffled_input_control_summary.json`.
- **Phase 5 context means (r / R²):** 16 bins `0.6361 / 0.4510`, 32 bins
  `0.6497 / 0.4732`, 64 bins `0.6602 / 0.4860`. Source:
  `results/tables/phase5/temporal_context_statistics.csv`.
- **Phase 5 channel means (r / R²):** 100% `0.6602 / 0.4860`, 50%
  `0.5520 / 0.3327`, 25% `0.4242 / 0.2086`. Source:
  `results/tables/phase5/channel_reduction_statistics.csv`.
- **Local CPU runtime (`2026-10-10`, single thread, Intel i3-1005G1):**
  ONNX model p50/p99 `219.8 / 383.2 µs`; full ONNX pipeline `292.1 / 814.5 µs`;
  PyTorch model `1294.2 / 2626.5 µs`. Source:
  `results/streaming/system_benchmarks_20261010_121211/runtime/runtime_benchmark_summary.json`.
- **Streaming replay:** 30,000 cycles; 0 deadline misses at 20 ms; inference
  p50/p99 `710.9 / 1257.8 µs`; send-to-completion p50/p99 `902.7 / 1595.8 µs`;
  345 reset gaps. Source:
  `results/streaming/system_benchmarks_20261010_121211/streaming/streaming_benchmark_summary.json`.
- **Important unit caveat:** physical RMSE/MAE mix `monk_g` (cm/s) and `monk_j`
  (m/s) in historical tables. See `docs/limitations.md`.

## 16. Reproducibility status

- Historical Phase-2 artifacts and Phase-3/4/5 result bundles exist and are
  internally consistent for the checks done in Stage 1.
- The three notebooks are historical; notebooks 02 and 03 have no saved outputs.
- The new package/scripts were extracted/reconstructed in Stage 2 and were not
  re-executed. See `REPRODUCIBILITY_STATUS.md`.
- Raw data are not included. A future user must download DANDI 000404.
- The C++ main target was not clean-built in Stage 2; the root CMake in the
  original repo is corrupted. A corrected CMake is provided but unverified.
- The Phase-8 demo video is incomplete (258 bytes) and excluded.

## 17. Known limitations

Major limitations:

1. Mixed target units across subjects (`cm/s` vs `m/s`) invalidate pooled
   physical error comparisons.
2. Historical rebinning scales spike counts by about `1/native_rate`; stored
   "counts" are not raw integer counts.
3. Velocity is derived from cursor position differences, not the provided NWB
   velocity.
4. No cross-session or cross-subject evaluation.
5. Phase-5 protocol name mentions holdout, but the code uses within-session
   trial splits.
6. Manuscript TCN architecture text does not match the code.
7. The manuscript tables use t-based CIs, while Phase-5 statistics use bootstrap
   CIs.
8. Deployment is session-specific and localhost-only; it does not prove
   closed-loop or hardware real-time safety.
9. Dataset/model/golden-vector redistribution terms are unresolved.

See `docs/limitations.md` and `audit/KNOWN_LIMITATIONS.md`.

## 18. Citation information

See `CITATION.cff`. The associated manuscript title in the historical metadata
is "Accuracy–Latency Trade-offs in Continuous Intracortical Kinematic Decoding".
Do not cite results until you have checked the limitations and provenance.

## 19. License and data availability

- **Code license:** MIT (see `LICENSE`), copied from the original project.
- **Dataset:** DANDI 000404 is available from DANDI under its own terms. It is
  not redistributed here.
- **Model weights, normalization statistics, golden vectors, and derived
  artifacts:** created from DANDI 000404 data. Redistribution rights are
  **not resolved** in this repository. Check the dataset terms before
  redistributing these files or making the repository public.
- **Paper figures/tables:** included as historical research evidence; verify
  manuscript and dataset terms before reuse.

See `LICENSING_NOTES.md` and `audit/`.
