# Known Limitations and Claims That Require Additional Evidence

This file lists limitations verified from source, artifacts, and read-only checks. It
distinguishes offline decoding, causal inference, online streaming, and real-time system
performance.

---

## 1. Scientific limitations

### 1.1 Session-specific models only

- Every model is trained and evaluated within a single recording session. There is no
  cross-session or cross-subject transfer evaluation.
- The benchmark has 13 sessions from only 2 subjects (`monk_g`: 9, `monk_j`: 4).
  Session is the repeated-measures unit; overlapping windows are not independent
  samples.
- The Phase-5 protocol string includes `subject_session_holdout`, but the code uses the
  Phase-2 within-session trial holdout splits. Do not describe it as subject/session
  holdout.
- Do not claim population-level generalization from 13 nested sessions.

### 1.2 Target units are mixed across subjects (critical)

- Raw NWB attributes (verified with `h5py`):
  - `monk_g` sessions: `cursor` unit `cm`, `decoder_state` unit `cm, cm/sec`.
  - `monk_j` sessions: `cursor` unit `m`, `decoder_state` unit `m, m/sec`.
- Phase-2 code performs no unit conversion and its specification/manifest hard-codes
  `cm/s` for all sessions. Derived velocity is therefore `cm/s` for `monk_g` and `m/s`
  for `monk_j` (factor 100 difference).
- Consequences:
  - `physical_rmse_*`, `physical_mae_*`, Phase-5 `mae_mean`/`rmse_mean`, paper Tables
    02/03, and any pooled physical-error figure mix units and are not directly
    comparable across subjects.
  - Scale-invariant metrics (Pearson r, R², normalized metrics) are unaffected.
  - The official `FINAL_TARGET_UNITS_AUDIT` did not resolve this because it looked in
    the wrong raw path (`RAW_ROOT_NOT_FOUND`).
- Required action before publication: convert to a common unit (e.g., convert `monk_j`
  m and m/s to cm and cm/s) or report physical errors separately by subject with
  explicit units; regenerate tables/figures.

### 1.3 Target definition is position-derived, not the provided velocity series

- Phase 2 derives velocity from `cursor` position differences
  (`v[t] = (pos[t] - pos[t-1]) / 0.02`), not from `decoder_state` velocity columns.
- In `monk_j/session3`, the derived 50 Hz velocity correlates only ~0.54–0.59 with the
  interpolated `decoder_state` velocity, with std ratios 1.02 and 1.62.
- This is a legitimate preprocessing choice only if documented; it means the benchmark
  target is not identical to the dataset's provided velocity signal. Do not call it
  "the NWB velocity" without qualification.

### 1.4 Neural count scaling defect

- `rebin_spike_counts` returns values scaled by approximately `native_dt`
  (`≈ 1/native_rate`) relative to true counts. The Phase-2 notebook's own check printed
  `0.9833368` max and `0.9833348` mean relative count difference for `monk_g/session0`
  (consistent with `1 - 1/60`).
- Because inputs are `sqrt`-transformed and train-only z-scored, a constant per-session
  scale cancels in normalized features. However:
  - Stored arrays and deployment golden inputs are not raw counts (golden
    `input_counts.bin` max = `0.0099999895`).
  - Any external pipeline or hardware that sends true integer/bin counts to the
    deployment server will be mis-normalized.
  - The stored artifacts cannot be interpreted as physical spike counts.

### 1.5 Controls and statistical scope

- Phase-3/4 persistence baseline and shuffled-input control cover only one session
  (`monk_j/session3`) and one model (TCN-V1), with 3 shuffle repeats. They are integrity
  controls, not a benchmark-wide control.
- Phase-5 provides train-mean baseline and oracle lag-1 diagnostics for all 13 sessions;
  the oracle lag-1 uses true prior test labels and is not deployable.
- Target autocorrelation differs strongly by subject: `monk_j` lag-1 r ≈ 0.98, while
  `monk_g` ranges ~0.03–0.41. This makes persistence-like predictions appear strong on
  `monk_j` and makes pooled interpretation risky.
- Phase-5 statistics use session-level bootstrap (10,000 resamples) and paired tests;
  channel subset seeds are averaged within session and are not independent sessions.
  Multiple-comparison correction is not applied in the main Phase-5 statistics tables
  (the gap-closure report applies Holm correction in a separate exploratory analysis).
- Paper Tables 05/06 use a t-based CI from `create_paper_artifacts.py::ci95`, which
  differs from the Phase-5 bootstrap CIs. Do not mix the two interval definitions.

### 1.6 Mean Velocity baseline

- The baseline predicts a constant training-mean vector. Pearson r is mathematically
  undefined; `safe_r` in the Phase-3/4 notebook maps it to `0.0`, and
  `all_experiments.csv` stores `r ≈ 3e-18`.
- The paper correctly reports N/A for Pearson r, but any regenerated table/figure from
  raw CSV must preserve the N/A correction.

### 1.7 Model/architecture documentation mismatch

- `paper_artifacts/main.tex` describes TCN-V1 as having a 64-dimensional 1×1 projection
  and dilations `{1,2,4,8,16}`. The code has 4 residual blocks with sizes
  `(32,64,64,64)`, kernel 3, dilations `[1,2,4,8]`, first conv C→32 k=3, ReLU, dropout
  0.1, residual additions. The algorithm block also omits residual/dropout and uses
  `sigma + epsilon` while code divides by `sigma` (floored at 1e-8 when computing
  stats).
- `deployment_manifest.json` correctly lists sizes/dilations/parameters; the manuscript
  must be corrected to match code.

---

## 2. Engineering limitations

### 2.1 Broken or stale build/source files

- `REPO/cpp/CMakeLists.txt` lines 25–26 are corrupted with shell fragments
  (`onnxruntime::onnxrunchmod +x scripts/phase8_visualizer_final.py`,
  `chmod +x scripts/run_phase8_final.shtime`). The main `neural_decoder` target cannot
  configure/build as committed.
- `cpp/phase8/CMakeLists.txt` is valid, but the cached `cpp/build_phase8/` tree contains
  stale absolute/placeholder paths and fails CMake regeneration. Build directories
  (`build/`, `cpp/build/`, `cpp/build_phase8/`) are non-portable generated artifacts.
- `scripts/run_phase8.sh` references missing `scripts/phase8_visualizer_v2.py` (the file
  is in `archive/legacy_scripts/`). `run_phase8_final.sh` uses
  `scripts/phase8_visualizer_final.py` and is the current path.
- `scripts/phase8_visualizer.py` is unused and differs from archived v2; the
  authoritative visualizer is `phase8_visualizer_final.py`.
- Leftover `scripts/benchmark_streaming.py.pre_repair_20261010_135327.bak` and
  `scripts/__pycache__/*.pyc`.

### 2.2 Missing dependency/configuration/documentation files

- README references `configs/`, `docs/reproduction.md`, `requirements/base.txt`, and
  `requirements/dev.txt`; none exist in the repo.
- No pinned Python environment is provided. The verification environment lacked
  `scipy`, `scikit-learn`, `pynwb`, and `h5py`, which are needed for Phase-2/3/4/5
  reproduction.
- No documented C++ build prerequisites beyond CMake/Ninja/ONNX Runtime; no clean build
  script for the main `neural_decoder` target.

### 2.3 Hard-coded paths and Kaggle coupling

- Phase-2/3/4/5 notebooks use `/kaggle/input/...` and `/kaggle/working/...` paths.
- Reports and manifests contain `/home/...` or `<LOCAL_HOME>` placeholders.
- `export/export_deploy.py` requires env vars `RUN34`, `P2`, `DEPLOY` with no example
  config.
- `create_paper_artifacts.py` manifest records parent absolute source paths and stale
  output directories (`figures/paper_artifacts`, `tables/paper_artifacts`).

### 2.4 Git hygiene and public-release risk

- `.gitignore` excludes `*.onnx`, `*.pt`, `*.bin`, `*.npy`, `*.npz`, `*.log`,
  `results/phase5/`, `results/phase8/`, `results/system_benchmarks/`, and build dirs.
  The current commit (135 files) therefore does not contain the deployment payload or
  most scientific evidence advertised in the README.
- Large duplicates exist at parent level: `kaggle_upload/neural-decoder-phase2/artifacts`
  (5.9 GB, identical to Phase-2 artifacts), zip archives of Phase-2/3-4/5 outputs, and
  two tar backups of the repo including build trees.
- Processed data are derived from DANDI 000404; dataset redistribution terms remain
  those of the original provider. Kaggle upload metadata declares `CC0-1.0` for the
  processed bundles, but that does not override the original dataset's terms. Code is
  MIT; model weights and derived data licensing should be stated explicitly.
- `paper_artifacts/main_00.tex`, `Neural-Decoding-2.pdf`, `figure_includes.tex`, and
  `paper_artifacts_manifest.json` are stale/duplicate and should not be shipped without
  cleanup.

### 2.5 Partial/incomplete artifacts

- `results/phase8/` mixes artifacts from 2026-10-05 and 2026-11-16; the demo video is
  258 bytes, `server.log` is 0 bytes, and `phase8_summary.json` is absent.
- `results/phase8_live_20261116_*` (7 dirs) contain only chain-selection JSON/NPY; no
  stream/server logs or summaries.
- `results/final_target_units_audit` has `RAW_ROOT_NOT_FOUND`.
- `results/gap_closure_evidence.zip` is not extracted into `results/`.
- `results/phase5/tables/existing_benchmark_audit.json` reports
  `raw_prediction_pairs_checked = 0` (only summary CSV was mounted on Kaggle).

---

## 3. Dataset limitations

- Single public dataset: DANDI 000404 version `0.230605.2024`, two monkeys, 13 sessions.
- Native sampling differs by subject: `monk_g` 60 Hz, `monk_j` 200 Hz; channel counts
  vary from 20 to 151 per session. There is no universal channel identity across
  sessions.
- Native target units differ by subject (`cm` vs `m`), as verified from NWB attributes.
- Trials are randomly split 70/15/15 per session with seed 42; no external validation
  set, no held-out session/subject, no prospective split.
- Some trials are dropped when fewer than 64 target-grid samples are available
  (`map_trials_to_grid`); e.g., `monk_j/session0` has 370 original trials and 322 usable
  trials (225+48+49 in `session_manifest.csv`).
- Raw NWB files are large and are not part of the repo; a third party must download
  them from DANDI and configure paths.

---

## 4. Deployment and real-time limitations

### 4.1 What the latency evidence actually measures

- Local runtime benchmark (`results/system_benchmarks/20261010_121211/runtime/`):
  single-sample CPU inference on one host (Intel Core i3-1005G1, 4 logical CPUs, Arch
  Linux, single-thread BLAS/OMP/ORT), 500 warm-up + 10,000 timed calls. It measures
  model-only and a defined "full pipeline" (input transform + inference + output
  transform) in Python/ONNX Runtime.
- Streaming benchmark: same-host localhost UDP replay of recorded session-3 windows,
  paced at 50 Hz, 30,000 cycles, with 345 reset gaps (80 ms) between reconstructed
  contiguous trial chains. `total_us` is send-to-inference-completion; it does not
  include neural acquisition, hardware transport, display, or closed-loop control.
- The 20 ms deadline is a nominal 50 Hz cycle reference; the C++ server summary
  hard-codes `deadline=20000.0 µs`. Reset gaps are excluded from steady-state jitter but
  included in wall duration.
- Repeated replay windows are not independent validation samples; the 30,000-cycle run
  reuses held-out windows across chains.
- Hardware/OS/build-specific timings are not hardware-independent guarantees.

### 4.2 Deployment input contract

- The C++ server expects Phase-2 scaled counts (`count × native_dt`, values ~0–0.01),
  applies `sqrt(max(0,x))`, then `(x - mu)/sigma`. It does not accept raw integer spike
  counts without rescaling.
- Deployment is session-specific (`monk_j/session3`, 21 channels). Normalization
  statistics and model weights do not transfer to other sessions/channels.
- `deployment/model/tcn_v1.pt` matches the Phase-3/4 session-3 checkpoint; the ONNX
  export is consistent with the runtime parity run (256 samples), but the final
  verification script's stored-golden check failed due to batch-shape misuse. A clean
  single-window golden check should be re-run.

### 4.3 What must not be claimed

- Do not claim clinical, implant, human, or hardware-in-the-loop real-time performance.
- Do not claim closed-loop control or user adaptation.
- Do not claim remote-network or acquisition-device latency from localhost UDP replay.
- Do not claim sub-millisecond end-to-end streaming latency; the measured
  send-to-completion P99 is ~1.596 ms on the tested host, and model-only ONNX P99 is
  ~0.383 ms.
- Do not claim the 258-byte demo video or partial `phase8_live_*` runs as complete
  demonstrations.
- Do not claim the deployment pipeline accepts raw spike counts as stored.

---

## 5. Reproducibility gaps

1. **No pinned environment**: missing `requirements/base.txt`, `requirements/dev.txt`,
   and docs. Needed packages include `dandi`, `pynwb`, `h5py`, `numpy`, `pandas`,
   `scipy`, `scikit-learn`, `matplotlib`, `torch`, `onnx`, `onnxruntime`; C++ needs
   CMake ≥3.20, Ninja, C++20 compiler, ONNX Runtime headers/library.
2. **Notebook-only Phase-2/3-4 code**: no standalone scripts; notebooks use Kaggle
   absolute paths and must be adapted.
3. **Notebook execution records incomplete**: notebooks 02 and 03 have 0 outputs and
   `execution_count=None`; only notebook 01 has outputs. Their execution is inferred
   from saved result bundles.
4. **Raw data not in repo**: DANDI 000404 must be downloaded; raw NWB files are in the
   parent directory only.
5. **Large processed artifacts not in git**: Phase-2 artifacts (5.9 GB) and most
   results are ignored by `.gitignore`; a clone of the current commit does not contain
   them.
6. **Path-dependent scripts**: `export_deploy.py` requires env vars; `create_paper_artifacts.py`
   manifest paths are stale; verification scripts contain local absolute paths.
7. **No clean C++ build**: root `cpp/CMakeLists.txt` corrupted; cached build trees
   non-portable; `run_phase8.sh` broken.
8. **No independent re-execution in Stage 1**: no notebooks were run, no models
   retrained, no packages installed, no C++ compiled. All verification here is
   read-only inspection/recomputation from saved arrays.
9. **No external dataset validation**: DANDI 000070 and other datasets are out of scope
   and not evaluated.

---

## 6. Claims that must not be made without additional evidence

- "The model generalizes across sessions/subjects." — Not tested; session-specific
  models only.
- "Physical RMSE/MAE are comparable across all 13 sessions." — False as stored; mixed
  cm/s and m/s units.
- "The pipeline preserves raw spike-count totals." — False; rebinning scales counts by
  ~1/native_rate (notebook diagnostic ~98.3% relative difference).
- "The target is the dataset-provided velocity." — False; it is position-difference
  derived and differs from `decoder_state` velocity.
- "The benchmark is fully reproducible from the current repo." — Missing dependencies,
  docs, configs, raw data, and ignored artifacts prevent a clean reproduction.
- "The C++ implementation builds from the committed source." — Root CMake is corrupted;
  only the Phase-8 CMake source is valid, and cached builds are stale.
- "ONNX and stored golden outputs are verified equivalent by the final verification
  report." — That check is WARN/failed due to batch-shape misuse; separate 256-sample
  parity evidence exists.
- "The Phase-8 interactive demo is complete." — Video is 258 bytes, server log empty,
  summary missing, timestamps mixed; live runs are partial.
- "The system is real-time safe / meets deadlines in general." — Only one host, one
  configuration, localhost UDP replay; 0 misses observed in that run does not establish
  general real-time safety.
- "The manuscript's TCN architecture description is accurate." — It contradicts the
  code (dilations/projection/residual details).
- "The paper tables' CIs are the same as the Phase-5 statistics CIs." — Different
  methods (t interval vs bootstrap).
- "The Mean Velocity baseline has Pearson r = 0." — Pearson r is undefined for constant
  predictions; report N/A.
- "The target units are resolved by the official audit." — Official audit returned
  `RAW_ROOT_NOT_FOUND`; this audit found mixed units directly from NWB attributes.
