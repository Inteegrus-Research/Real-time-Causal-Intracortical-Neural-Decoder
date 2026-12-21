# Project File Map — Source, Notebooks, Results, Duplicates

Paths are relative to:

- `PROJECT_ROOT` = `~/Research/Real-time Causal Intracortical Neural Decoder/`
- `REPO` = `PROJECT_ROOT/realtime-neural-decoder/`

Notebooks and results were inspected read-only. "Authoritative" below means "best
available source of truth for the present release", not "scientifically certified".

---

## 1. Top-level project inventory

### 1.1 Notebooks (parent level)

| File | Size | Cells | Outputs / execution | Role | Status |
|---|---:|---:|---|---|---|
| `PROJECT_ROOT/project-1-phase-2-dandi-000404-data-pipeline.ipynb` | 484,708 B | 61 (51 code, 10 md) | Execution counts 1–50, no error outputs, figures/tables present; final cell unexecuted | Phase-2 source of truth | Authoritative |
| `PROJECT_ROOT/phase3_4_FINAL_ready_to_commit.ipynb` | 84,202 B | 33 (31 code, 2 md) | **0 outputs, all execution_count None** | Phase-3/4 benchmark source | Authoritative code; execution inferred from outputs |
| `PROJECT_ROOT/phase5_research_experiments_single_cell.ipynb` | 69,515 B | 1 code cell | **0 outputs, execution_count None** | Phase-5 ablation source | Duplicate of `REPO/scripts/further_research_experiments.py` (line-identical) |

Important: the Phase-2 notebook is the only notebook that retains execution outputs.
The other two are unexecuted code records. README's statement that "notebooks are
retained as execution records" is therefore only true for notebook 01.

### 1.2 Result directories (parent level)

| Path | Size | Contents | Role | Status |
|---|---:|---|---|---|
| `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/artifacts/` | 5.9 GB | 13 session dirs × 13 files + `phase2_specification.json`, `session_manifest.csv` = 171 files | Phase-2 model-ready data + normalization stats | Authoritative Phase-2 artifact |
| `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/raw/000404/` | large | 13 NWB files, `dandiset.yaml` | Raw DANDI download | Authoritative raw data source |
| `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/reports/dataset_manifest.csv` | small | 13 NWB rows with Kaggle paths/sizes | Phase-2 manifest | Authoritative report |
| `PROJECT_ROOT/phase-2-datapipeline-outputs/__results___files/` | — | 3 PNGs (`__results___40_*.png`) | Exported notebook QC figures | Derived/duplicate |
| `PROJECT_ROOT/phase-3-4-models-outpus/phase3_4_benchmark_final/` | ~89 MB incl. zip | 117 `runs/` dirs, `all_experiments.csv` (117×77), summaries, matrices, controls, acceptance, figures | Phase-3/4 benchmark result | Authoritative Phase-3/4 output |
| `PROJECT_ROOT/phase-3-4-models-outpus/__results___files/` | — | 8 PNGs | Exported notebook figures | Derived |
| `PROJECT_ROOT/phase5_research_experiments_bundle/` | ~50 MB | 117 `runs/`, 117 `predictions/*.npz`, `tables/`, `figures/`, manifests, handoff | Phase-5 result | Authoritative Phase-5 output (duplicated in REPO) |
| `PROJECT_ROOT/kaggle_upload/neural-decoder-phase2/` | 5.9 GB | `artifacts/<subject>/<session>/...` (171 files), `phase2_specification.json`, `session_manifest.csv`, `dataset_manifest.csv`, `dataset-metadata.json` | Kaggle upload bundle | Exact duplicate of Phase-2 artifacts (verified identical file list and sample hash); top-level manifests are duplicates |
| `PROJECT_ROOT/kaggle_upload/neural-decoder-phase3-4-results/` | small | 22 result summary files + `dataset-metadata.json` (no `runs/`) | Kaggle upload bundle of Phase-3/4 summaries | Subset of authoritative Phase-3/4 output; not authoritative for raw predictions |

### 1.3 Archives and backups (parent level)

| File | Role | Recommendation |
|---|---|---|
| `phase-2-datapipeline-outputs.zip` (971 MB) | Zip of Phase-2 outputs | Archive/exclude; duplicates directory |
| `phase-3-4-models-outpus.zip` (87 MB) | Zip of Phase-3/4 outputs | Archive/exclude |
| `phase5_research_experiments_bundle.zip` (46 MB) | Zip of Phase-5 bundle | Archive/exclude |
| `realtime-neural-decoder-pre-cleanup-20261116_125550.tar.gz` (114 MB) | Full repo backup including build trees | Archive/exclude |
| `nrd-release-backup-20261116_130110.tar.gz` (128 MB) | Full repo backup including build trees | Archive/exclude |

---

## 2. Repository inventory (`REPO/`)

Git status: one commit `c9183db` (`Updated artifacts`), 135 tracked files.
Large/generated paths are git-ignored (see Section 6).

### 2.1 Notebooks

| Repo path | Source | Relation |
|---|---|---|
| `notebooks/kaggle/01_phase2_dandi_000404_data_pipeline.ipynb` | `PROJECT_ROOT/project-1-phase-2-dandi-000404-data-pipeline.ipynb` | Byte-identical (`cmp` = same) |
| `notebooks/kaggle/02_phase3_4_continuous_decoder_benchmark.ipynb` | `PROJECT_ROOT/phase3_4_FINAL_ready_to_commit.ipynb` | Byte-identical |
| `notebooks/kaggle/03_phase5_ablation_and_robustness_experiments.ipynb` | `PROJECT_ROOT/phase5_research_experiments_single_cell.ipynb` | Byte-identical; also identical to `scripts/further_research_experiments.py` |
| `notebooks/README.md` | — | Explains Kaggle order; omits that 02/03 have no outputs |

### 2.2 Scripts and analysis code

| Path | Lines | Purpose | Authoritative? | Notes |
|---|---:|---|---|---|
| `scripts/further_research_experiments.py` | 814 | Phase-5 single-cell script (imports/config/train/audit/export) | Yes (equals notebook 03) | Duplicate of notebook 03 |
| `scripts/benchmark_runtime.py` | 277 | PyTorch/ONNX parity + single-sample latency benchmark | Yes | Writes `results/system_benchmarks/<run>/runtime/*` |
| `scripts/benchmark_streaming.py` | 446 | Paced UDP replay benchmark + integrity summary | Yes | Has leftover `.pre_repair_20261010_135327.bak` |
| `scripts/stream_sender.py` | 200 | Standalone UDP sender / protocol helper | Secondary | Protocol logic also in `phase8_protocol.py` |
| `scripts/phase8_protocol.py` | 92 | Packet pack/unpack (`NRD1`, `SEED`, `RESET`, `DONE`, `PRED`) | Yes | Used by streaming benchmark |
| `scripts/analyze_phase8.py` | 31 | Legacy Phase-8 analyzer of `stream_log.csv` vs reference/truth | Yes (legacy) | Called by `run_system_benchmarks.sh` |
| `scripts/phase8_visualizer_final.py` | 2406 | Interactive Phase-8 visualizer / video recorder | Yes for demo | Used by `run_phase8_final.sh` |
| `scripts/phase8_visualizer.py` | 678 | Older visualizer | Unclear/obsolete | Not referenced by scripts; differs from archived v2 |
| `archive/legacy_scripts/phase8_visualizer_v2.py` | 672 | Legacy visualizer | Obsolete | Referenced by broken `run_phase8.sh` |
| `archive/legacy_scripts/phase8_visualizer_buggy.py` | 171 | Legacy buggy visualizer | Obsolete | Keep only if historical archive is wanted |
| `scripts/make_final_report.py` | 121 | Builds `SYSTEMS_BENCHMARK_REPORT.md` and paper-ready CSVs | Yes | Reads runtime/streaming summaries |
| `scripts/prepare_research_artifacts.sh` | 77 | Collects evidence files into `results/scientific_evidence` | Yes | Verification/support script |
| `scripts/run_system_benchmarks.sh` | 94 | Orchestrates build + runtime + streaming + reports | Yes | Primary benchmark entry point |
| `scripts/run_phase8_final.sh` | 185 | Interactive Phase-8 demo runner | Yes for demo | Requires GUI/recording dependencies |
| `scripts/run_phase8.sh` | 36 | Older demo runner | Stale/broken | References missing `scripts/phase8_visualizer_v2.py` |
| `scripts/build_phase8.sh` | 8 | Builds `cpp/phase8` to `cpp/build_phase8` | Yes | Source CMake is valid; cached build dir is stale |
| `scripts/install_phase8_deps.sh` | 5 | Dependency helper | Incomplete | No package pinning |
| `export/export_deploy.py` | 451 | Reconstructs TCN-V1, loads Phase-3/4 checkpoint, checks predictions, exports ONNX/PT/stats/golden | Yes | Env vars `RUN34`, `P2`, `DEPLOY` |
| `create_paper_artifacts.py` | 808 | Generates figures, LaTeX tables, manifest from result CSVs with hard-coded schema/aliases | Yes | Writes to configurable output dirs; manifest has stale output paths |
| `nrd_close_three_gaps.py` | 193 | Extracts notebook cells, NWB target metadata, paired comparisons into `results/gap_closure_evidence` | Audit support | Its output is zipped, not unpacked in `results/` |
| `nrd_final_verification.py` | 367 | Non-destructive verification checks | Audit support | Produced `results/final_verification_20261116_164552/` |
| `scripts/__pycache__/phase8_protocol.cpython-311.pyc`, `.cpython-314.pyc` | — | Compiled cache | Exclude | Ignored by git |
| `scripts/benchmark_streaming.py.pre_repair_20261010_135327.bak` | — | Backup | Exclude | Ignored by git |

### 2.3 C++ implementation

| Path | Purpose | Status |
|---|---|---|
| `cpp/include/neural_decoder.hpp` | `NeuralDecoder` class wrapper around ONNX Runtime, normalization and denormalization | Source, valid looking |
| `cpp/src/main.cpp` | Golden-vector check + local latency smoke test using `deployment/*` files | Source; cannot rebuild with corrupted root CMake |
| `cpp/CMakeLists.txt` | Builds `neural_decoder` from `src/main.cpp` | **Corrupted at lines 25–26** (shell fragments mixed into `target_link_libraries`) |
| `cpp/phase8/stream_server.cpp` | UDP real-time streaming server (ring buffer, SEED/RESET/NRD1/PRED, writes logs/summary) | Authoritative streaming implementation |
| `cpp/phase8/CMakeLists.txt` | Builds `nrd_stream_server` with ONNX Runtime + pthread/dl | Valid CMake source; `build_phase8/` cache is stale |
| `cpp/build/`, `cpp/build_phase8/`, `build/` | Generated CMake/Ninja trees and binaries | Ignored by git; non-portable; exclude from release |

### 2.4 Deployment artifacts (`REPO/deployment/`)

| Path | Size | Contents | Provenance |
|---|---:|---|---|
| `deployment/deployment_manifest.json` | small | Model/dimensions/preprocessing/postprocessing/verification metadata | Tracked, but model/stats/golden are ignored by git |
| `deployment/model/tcn_v1.onnx` | 365,596 B | ONNX export, input `[1,64,21]`, output `[1,2]`, opset 18 | Derived from Phase-3/4 session3 checkpoint |
| `deployment/model/tcn_v1.pt` | 311,593 B | PyTorch checkpoint | **SHA-256 identical** to Phase-3/4 `monk_j/session3/TCN-V1/model.pt` |
| `deployment/stats/neural_mu.bin`, `neural_sigma.bin` | 84 B each | float32[21] | Equal to Phase-2 session3 `.npy` stats (max diff 0.0) |
| `deployment/stats/velocity_mu.bin`, `velocity_sigma.bin` | 8 B each | float32[2] | Equal to Phase-2 session3 `.npy` stats (max diff 0.0) |
| `deployment/golden/input_counts.bin` | 5,376 B | float32 64×21 raw scaled counts | Max value 0.0099999895 (Phase-2 scaling) |
| `deployment/golden/input_normalized.bin` | 5,376 B | float32 64×21 | Matches `(sqrt(max(counts,0))-mu)/sigma` exactly |
| `deployment/golden/output_normalized.bin` | 8 B | float32[2] | Golden model output (normalized) |
| `deployment/golden/output_physical.bin` | 8 B | float32[2] | Matches normalized×sigma+mu (max diff 3.7e-9) |
| `deployment/golden/stream_windows_counts.npy` | 12.7 MB | (2368,64,21) | Session-3 test windows in count scale, not normalized X_test |
| `deployment/golden/stream_reference_prediction.npy` | 19,072 B | (2368,2) | Python reference predictions for stream windows |
| `deployment/golden/stream_true_velocity.npy` | 19,072 B | (2368,2) | True physical targets for stream windows |

### 2.5 Results inside the repository

| Path | Contents | Relation to parent / status |
|---|---|---|
| `results/phase5/` | Full copy of `PROJECT_ROOT/phase5_research_experiments_bundle/` plus `LOCAL_COPY_PROVENANCE.txt` | Exact copy (only extra provenance file); ignored by git |
| `results/phase5/runs/`, `predictions/`, `tables/`, `figures/` | 117 runs, 117 NPZ, tables, 5 figures | Authoritative Phase-5 evidence; ignored by git |
| `results/system_benchmarks/20261010_121211/` | Runtime, streaming, reports, logs, environment, lscpu, paper-ready tables | Authoritative local benchmark evidence; ignored by git |
| `results/system_benchmarks/streaming_smoke_20261010_135327/` | Smaller smoke streaming run (1200 cycles), logs and summary | Secondary/smoke; ignored by git |
| `results/system_benchmarks/latest` | Symlink to `20261010_121211` | Convenience link |
| `results/phase8/` | `stream_log.csv` (1500 rows), `phase8_server_summary.json`, chain summary, source/segment `.npy`, empty `server.log`, 258-byte `.mp4`, visualizer logs | Mixed/partial demo evidence; mostly ignored by git |
| `results/phase8_live_20261116_132206/`, `..._165444/`, `..._180615/`, `..._180703/`, `..._180756/`, `..._180911/`, `..._180932/` | Only `stream_chain_summary.json` + `stream_segment_starts.npy` + `stream_source_order.npy` | Partial live-run metadata; no inference logs/summaries |
| `results/final_verification_20261116_164552/` | Verification report, `checks.csv`, ONNX golden test log, inventories, hashes, manifest snapshot | Verification snapshot (29 PASS/7 WARN/2 FAIL) |
| `results/mean_velocity_diagnosis/` | Diagnosis md/json, prediction audit CSV, source rows, metrics CSV | Audit evidence for Mean Velocity r handling |
| `results/final_target_units_audit/` | Audit md/json, mean-velocity prediction audit, preprocessing keyword hits | Official audit returned `RAW_ROOT_NOT_FOUND`; incomplete |
| `results/scientific_evidence/` | `evidence_inventory.json`, `nwb_timeseries_metadata.csv`, collected experiment CSVs, `previous_verification/` duplicate report, implementation/keyword hit logs | Supporting evidence bundle; duplicates report/data |
| `results/gap_closure_evidence.zip` | 8 files: source notebook cell dump, NWB target series CSV, paired comparisons vs TCN-V1, statistical report, phase-2 manifests | Zip only; not extracted; ignored by git (zip) |

### 2.6 Paper artifacts

| Path | Contents | Status |
|---|---|---|
| `paper_artifacts/main.tex` | Current manuscript source (544 lines) | Contains TCN architecture description errors (Section 4.5 of audit) and cautious unit caveat |
| `paper_artifacts/main_00.tex` | Older variant (differs in title/citation, figure/table order, AI-use statement) | Non-authoritative/duplicate |
| `paper_artifacts/Neural-Decoding-2.pdf` | Compiled manuscript PDF | Derived output |
| `paper_artifacts/figures/figure_00_architecture.pdf` | Workflow/architecture figure | Used by `main.tex` |
| `paper_artifacts/figures/figure_00_scientific_workflow.pdf` | Additional workflow figure | Unused by `main.tex` |
| `paper_artifacts/figures/figure_01_TCN_architecture_reference_exact.pdf` | TCN reference diagram | Unused by `main.tex`; note architecture drawing should be checked against code |
| `paper_artifacts/figures/figure_02`–`figure_08` (`.pdf/.png/.tif`) | Performance, heatmap, tradeoff, axis-specific, context, channel, latency figures | Used by `main.tex`; file names match |
| `paper_artifacts/figures/figure_includes.tex` | Draft include blocks | **Stale/broken reference** to `figure_01_study_workflow.pdf` (missing) and `figures/paper_artifacts/` paths |
| `paper_artifacts/tables/table_01`–`table_08_*.tex` | LaTeX tables | Paths exist; values mostly match source data; Tables 02/03 mix physical units; Tables 05/06 CIs use different method than Phase-5 stats tables |
| `paper_artifacts/tables/benchmark_rows_standardized.csv` | 117 rows, renamed models (`B0`…`M3`) | Matches `all_experiments.csv` on r/R²/RMSE/MAE exactly; p99_ms differs from `cpu_latency_p99_ms` (source is device/other latency; check provenance before reuse) |
| `paper_artifacts/tables/mean_velocity_session_metrics.csv` | Mean Velocity per-session metrics | Derived; confirms constant baseline |
| `paper_artifacts/references.md` | Reference list | Manual reference list |
| `paper_artifacts_manifest.json` | Source paths + SHA-256 + figure/table inventory | Stale output paths (`figures/paper_artifacts`, `tables/paper_artifacts`); parent absolute paths; `generated_utc` 2026-10-11 |
| `paper_artifacts_mean_velocity_validation.json` | Mean Velocity r=N/A validation metadata | Consistent with diagnosis |
| `README.md` | Project description/quick start | References missing `configs/`, `docs/reproduction.md`, `requirements/base.txt`, `requirements/dev.txt`; overstates notebook execution records and committed deployment artifacts |
| `CITATION.cff`, `LICENSE`, `.gitignore`, `experiments/README.md`, `notebooks/README.md` | Metadata/docs | Present; license MIT (code), dataset terms separate |

---

## 3. Parent file-to-output mapping

| Source implementation | Primary generated output | Evidence chain |
|---|---|---|
| Phase-2 notebook cells 4–14, 30–59 | `phase-2-datapipeline-outputs/neural_decoder/artifacts/<subject>/<session>/*` (13×13 files) | Notebook outputs show discovery, processing, split counts, window shapes, leakage audits, save confirmations; artifacts present |
| Phase-2 notebook cells 40, 56–58 | `phase-2-datapipeline-outputs/__results___files/*.png` (3), `phase2_specification.json`, `session_manifest.csv` | Notebook visuals; artifacts present |
| Phase-2 notebook cell 47 (`split_trials`) | Trial split metadata in `metadata_*.csv` | Phase-5 `phase2_artifact_audit.csv` and Phase-3/4 `phase2_audit.csv` confirm disjoint trials |
| Phase-3/4 notebook `run_one`/`train`/`metrics` | `phase-3-4-models-outpus/phase3_4_benchmark_final/runs/<subject>/<session>/<model>/{metrics.json,model.pt,history.csv,y_*.npy}` | Recomputed predictions match metrics; acceptance PASS; 117/9/13 counts verified |
| Phase-3/4 notebook summary cells | `all_experiments.csv`, `paper_model_summary.csv`, `subject_model_summary.csv`, `axis_metrics_summary.csv`, `engineering_summary.csv`, `matrix_*.csv`, figures, controls, `final_acceptance.json`, `PHASE3_4_HANDOFF.md` | Verified against `all_experiments.csv` and recomputed run arrays |
| Phase-5 script/notebook `train_one` | `phase5_research_experiments_bundle/runs/<subject>/<session>/context_*/...` (117 dirs) and `predictions/*.npz` (117) | 117 metric JSONs, 117 NPZs; recomputed r/MAE match table |
| Phase-5 aggregation code | `tables/ablation_metrics.csv`, `ablation_condition_summary.csv`, `temporal_context_statistics.csv`, `channel_reduction_statistics.csv`, `channel_subset_seed_variability.csv`, `session_condition_metrics.csv`, `matrix_*.csv`, `baseline_diagnostics.csv`, `target_lag1_autocorrelation.csv`, `accuracy_latency_parameter_tradeoff.csv`, `phase2_artifact_audit.csv`, `phase5_acceptance.json`, `figures/*.png` | Verified counts, sample recomputation, summary means |
| `export/export_deploy.py` | `deployment/model/tcn_v1.{pt,onnx}`, `deployment/stats/*.bin`, `deployment/golden/*`, `deployment_manifest.json` | PT hash equals Phase-3/4 checkpoint; stats equal Phase-2 session3; golden normalization reconstructs; onnx parity in runtime benchmark |
| `cpp/phase8/stream_server.cpp` + `scripts/benchmark_streaming.py` | `results/system_benchmarks/20261010_121211/streaming/*`, `results/phase8/*` | 30,000-cycle summary/log present; demo log 1500 rows matches reference predictions |
| `scripts/benchmark_runtime.py` | `results/system_benchmarks/20261010_121211/runtime/*` | Runtime JSON and latency samples present; report tables 07/08 match |
| `create_paper_artifacts.py` | `paper_artifacts/figures/*`, `paper_artifacts/tables/*`, `paper_artifacts_manifest.json`, `paper_artifacts_mean_velocity_validation.json` | Tables 02–08 verified against source CSVs (with CI-method caveat); manifest paths stale |
| `scripts/prepare_research_artifacts.sh`, `nrd_close_three_gaps.py`, `nrd_final_verification.py` | `results/scientific_evidence/`, `results/gap_closure_evidence.zip`, `results/final_verification_*` | Verification outputs present |

---

## 4. Authoritative, duplicate, obsolete, incomplete, and ambiguous files

### Authoritative (best available)

- Phase-2 code: `PROJECT_ROOT/project-1-phase-2-dandi-000404-data-pipeline.ipynb`
  (copied in repo notebook 01).
- Phase-2 data: `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/artifacts/`
  (identical copy in `kaggle_upload/neural-decoder-phase2/artifacts/`).
- Phase-3/4 code: `PROJECT_ROOT/phase3_4_FINAL_ready_to_commit.ipynb`
  (copied in repo notebook 02).
- Phase-3/4 results: `PROJECT_ROOT/phase-3-4-models-outpus/phase3_4_benchmark_final/`.
- Phase-5 code: `REPO/scripts/further_research_experiments.py` (identical to notebook 03).
- Phase-5 results: `PROJECT_ROOT/phase5_research_experiments_bundle/` =
  `REPO/results/phase5/`.
- Deployment: `REPO/deployment/` (manifest tracked; payload currently ignored by git).
- Streaming code: `REPO/cpp/phase8/stream_server.cpp`,
  `REPO/scripts/benchmark_streaming.py`, `phase8_protocol.py`, `stream_sender.py`.
- Runtime evidence: `REPO/results/system_benchmarks/20261010_121211/`.
- Verification/audit outputs: `REPO/results/final_verification_20261116_164552/`,
  `REPO/results/mean_velocity_diagnosis/`, `REPO/results/final_target_units_audit/`
  (last is incomplete as noted).

### Exact or near-exact duplicates

- `REPO/notebooks/kaggle/01...` = parent Phase-2 notebook (byte-identical).
- `REPO/notebooks/kaggle/02...` = parent Phase-3/4 notebook (byte-identical).
- `REPO/notebooks/kaggle/03...` = parent Phase-5 notebook = `REPO/scripts/further_research_experiments.py` (identical line content).
- `REPO/results/phase5/` = parent `phase5_research_experiments_bundle/` (only extra `LOCAL_COPY_PROVENANCE.txt`).
- `kaggle_upload/neural-decoder-phase2/artifacts/` = `phase-2-datapipeline-outputs/neural_decoder/artifacts/` (171-file list same; sample `X_test.npy` MD5 identical).
- `kaggle_upload/neural-decoder-phase3-4-results/` = summary-only subset of `phase-3-4-models-outpus/phase3_4_benchmark_final/` (no `runs/`).
- `results/scientific_evidence/previous_verification/FINAL_VERIFICATION_REPORT.md` duplicates `results/final_verification_20261116_164552/FINAL_VERIFICATION_REPORT.md` (same timestamp/content head).
- Parent zip archives duplicate the corresponding unzipped directories; parent tar archives duplicate the repo (including ignored build trees).
- `paper_artifacts/tables/benchmark_rows_standardized.csv` is a renamed/reformatted derivative of `all_experiments.csv`.
- `paper_artifacts/main_00.tex` is an older manuscript variant; `Neural-Decoding-2.pdf` is a compiled derivative.

### Obsolete / stale / broken

- `REPO/scripts/phase8_visualizer.py` (unused older visualizer), `archive/legacy_scripts/phase8_visualizer_v2.py` and `..._buggy.py` (legacy; v2 referenced by broken `run_phase8.sh`).
- `REPO/scripts/run_phase8.sh` references missing `scripts/phase8_visualizer_v2.py`.
- `REPO/cpp/CMakeLists.txt` corrupted; `REPO/cpp/build/`, `cpp/build_phase8/`, root `build/` contain stale absolute/placeholder paths.
- `REPO/scripts/benchmark_streaming.py.pre_repair_20261010_135327.bak`, `scripts/__pycache__/*.pyc`.
- `paper_artifacts/figures/figure_includes.tex` references a nonexistent `figure_01_study_workflow.pdf` and wrong directories.
- `paper_artifacts_manifest.json` output dirs (`figures/paper_artifacts`, `tables/paper_artifacts`) do not match actual `paper_artifacts/figures` and `paper_artifacts/tables`.
- README references nonexistent `configs/`, `docs/reproduction.md`, `requirements/base.txt`, `requirements/dev.txt`.
- `results/phase8` mixes runs from different dates: `phase8_server_summary.json` and `stream_log.csv` dated 2026-11-16 18:10, while chain summary/source order/visualizer logs/video dated 2026-10-05; video is 258 bytes.
- `results/phase8_live_*` are partial chain-selection runs without server/stream outputs.
- `results/final_target_units_audit` attempted wrong raw path (`phase-2-datapipeline-outputs/raw/000404`), so its NWB metadata audit is stale/incomplete.

### Ambiguous / missing

- No standalone Phase-2 or Phase-3/4 scripts exist; the code lives only in notebooks. Refactoring into modules in Stage 2 requires copying/validating notebook code.
- No `requirements/`, `configs/`, or `docs/` files exist in the repo despite README references.
- No explicit mapping file between Phase-3/4 run `metrics.json` and paper figure/table generation beyond the source path recorded in `paper_artifacts_manifest.json`.
- `paper_artifacts/tables/table_05/06` CIs were generated with `create_paper_artifacts.py::ci95` (t interval), while Phase-5 statistics tables use 10,000-replication bootstrap; both exist and differ in interval endpoints.
- `paper_artifacts/tables/benchmark_rows_standardized.csv` has a `p99_ms` column that does not equal `all_experiments.csv` `cpu_latency_p99_ms` (max diff 4.87 ms); source column selection should be verified before public reuse (likely a device/other latency column).
- Phase-8 `results/phase8` and `results/system_benchmarks` both contain some overlapping streaming artifacts with different dates and cycle counts; they are not interchangeable.
- `results/gap_closure_evidence.zip` has never been extracted into `results/gap_closure_evidence/`; its contents are only accessible from the zip.

---

## 5. Where important artifacts originated

- 13 session NWB files: downloaded from DANDI `000404/0.230605.2024` by Phase-2 notebook cell 4.
- Phase-2 `.npy`/`.csv` artifacts: saved by notebook cell 56 to Kaggle
  `/kaggle/working/neural_decoder/artifacts/`, later copied to parent and uploaded as
  Kaggle dataset `keerthikumarkj/neural-decoder-phase2`.
- Phase-3/4 `runs/` and summaries: produced on Kaggle (experiment config records
  Python 3.12.13, PyTorch 2.10.0+cu128, CUDA) by notebook 02; `all_experiments.csv` was
  uploaded as `keerthikumarkj/neural-decoder-phase3-4-results` (summaries only).
- Phase-5 runs/predictions/tables: produced on Kaggle (environment records Python 3.13.15,
  torch 2.11.0+cu128, Tesla T4) by notebook 03 / equivalent script; copied to repo
  `results/phase5/` and logged in `LOCAL_COPY_PROVENANCE.txt` with `<LOCAL_HOME>`
  placeholders.
- Deployment artifacts: produced by `export/export_deploy.py` from the Phase-3/4
  `monk_j/session3/TCN-V1/model.pt` checkpoint and Phase-2 `monk_j/session3` stats.
- System benchmark outputs: produced locally on 2026-10-10 by
  `scripts/run_system_benchmarks.sh` (host Intel i3-1005G1, Arch Linux, single-thread
  runtime), logged under `results/system_benchmarks/20261010_121211/`.
- Phase-8 demo outputs: produced by interactive/final demo scripts; `results/phase8`
  mixes artifacts from an earlier Oct 5 run and a Nov 16 server run.
- Paper artifacts: generated by `create_paper_artifacts.py` (manifest timestamp
  2026-10-11) from Phase-3/4 and Phase-5 CSVs and the system benchmark run; the
  resulting figures/tables were later reorganized under `paper_artifacts/`.
- Verification/audit outputs: generated by `nrd_final_verification.py`,
  `nrd_close_three_gaps.py`, and ad-hoc audit scripts on 2026-11-16.

---

## 6. Files to retain / reconstruct / consolidate / archive / exclude (recommendation only; nothing was moved)

### Retain in future `public_repo/`

- `README.md` (rewrite to remove false claims/paths), `LICENSE`, `CITATION.cff`.
- Three notebooks under `notebooks/` as historical execution records, with honest notes
  about which have outputs; add refactored phase scripts/modules if Stage 2 does that.
- `scripts/further_research_experiments.py`, `benchmark_runtime.py`,
  `benchmark_streaming.py`, `stream_sender.py`, `phase8_protocol.py`,
  `make_final_report.py`, `run_system_benchmarks.sh`, `run_phase8_final.sh`,
  `build_phase8.sh`, `prepare_research_artifacts.sh` (fix paths/docs).
- `export/export_deploy.py`, `cpp/phase8/*`, `cpp/include/neural_decoder.hpp`,
  `cpp/src/main.cpp` (fix `cpp/CMakeLists.txt` or remove broken target).
- `deployment/` (decide whether to commit model/stats/golden binaries; if kept, adjust
  `.gitignore` and license statement; they are small enough except golden npy ~12.7 MB).
- `paper_artifacts/` after cleaning stale `figure_includes.tex`/manifest paths and
  correcting TCN description/tables; include cleaned `main.tex`.
- `results/phase5/` (or a compact subset: tables, key predictions, manifests, figures),
  `results/system_benchmarks/20261010_121211/` (logs/summaries/report),
  `results/mean_velocity_diagnosis/`, `results/final_verification_20261116_164552/`,
  `results/phase8/` only if annotated as partial/demo, `results/scientific_evidence/`
  after deduplication.
- Audit reports in `public_repo/audit/`.

### Reconstruct / consolidate in Stage 2

- Add `requirements/base.txt` and `requirements/dev.txt` (pinned/lower-bound versions)
  and `docs/reproduction.md`; add `configs/project_defaults.json` or equivalent.
- Refactor notebook-only Phase-2 and Phase-3/4 code into importable scripts/modules;
  parameterize paths instead of `/kaggle/...`.
- Fix `cpp/CMakeLists.txt`; remove generated build trees and `.bak`/`__pycache__`.
- Correct unit handling (convert `monk_j` m to cm or report all metrics as
  subject-unit-specific; fix `phase2_specification.json`/manifests and paper tables).
- Add a provenance/status table for every result artifact (mirroring `PROVENANCE.md`).
- Reconcile CI method and `p99_ms` column between paper tables and source statistics, or
  document the difference.

### Archive (outside public repo or `archive/`)

- `kaggle_upload/` duplicates, parent zip/tar backups, `__results___files/`, raw NWB
  data (large, dataset redistribution terms), Phase-2 artifacts (5.9 GB; keep external
  download instructions instead of committing).
- Legacy visualizers and `scripts/run_phase8.sh` (or fix and move to `archive/`).
- `paper_artifacts/main_00.tex`, `Neural-Decoding-2.pdf` if regenerated.

### Exclude from public repo

- `.npy/.npz/.bin/.onnx/.pt` ignored files unless intentionally force-added with clear
  licensing and size policy.
- Build outputs (`build/`, `cpp/build/`, `cpp/build_phase8/`), `*.pyc`, `*.bak`.
- Large raw data and Kaggle-specific absolute-path manifests.
- Files containing local absolute home paths or `<LOCAL_HOME>` placeholders unless
  sanitized.
- `results/phase8_live_*` partial runs (or annotate as partial; do not present as
  complete evidence).
- `results/gap_closure_evidence.zip` duplicate if extracted; do not ship both.
