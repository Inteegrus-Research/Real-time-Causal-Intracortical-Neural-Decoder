# Provenance Classification

Categories (as required for Stage 1):

- `HISTORICALLY_EXECUTED_WITH_EVIDENCE`
- `EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED`
- `SOURCE_PRESENT_EXECUTION_UNVERIFIED`
- `PARTIAL_OR_FAILED_EXECUTION`
- `RECONSTRUCTED_OR_INFERRED`
- `PROPOSED_FUTURE_WORK`

"Evidence" here means saved outputs/logs/arrays that can be inspected. It does not mean
the scientific interpretation is correct. All checks below were read-only.

---

## 1. Phase 2 — DANDI 000404 data pipeline

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **Phase-2 notebook execution**:
  `PROJECT_ROOT/project-1-phase-2-dandi-000404-data-pipeline.ipynb`.
  Evidence: 50 numbered code-cell executions (1–50), no error outputs, printed download
  log for 13 NWB files, printed dataset audit tables, split counts, window shapes,
  leakage/causality checks, and save confirmations. Final cell (index 60) unexecuted.
- **DANDI download of 13 NWB sessions**:
  Evidence: notebook cell 4 output lists all 13 files with sizes; raw files exist under
  `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/raw/000404/` (13 `.nwb`).
- **Phase-2 session artifacts**:
  `PROJECT_ROOT/phase-2-datapipeline-outputs/neural_decoder/artifacts/` (171 files:
  13 sessions × 13 files + `phase2_specification.json` + `session_manifest.csv`).
  Evidence: files exist; shapes/metadata match notebook outputs; Phase-5
  `phase2_artifact_audit.csv` reports all core checks true; Phase-3/4 `phase2_audit.csv`
  reports trial leakage false? (column `trial_leakage_ok` all true in audit; verified
  in Phase-5 audit CSV).
- **Trial-level split and causal window construction**:
  Evidence: code in notebook cells 47/51 and saved `metadata_*.csv`; Phase-5 audit
  confirms disjoint trial IDs and 64-bin shapes; notebook cell 55 prints causal window
  check.
- **Train-only normalization statistics**:
  Evidence: `neural_mu/sigma.npy`, `velocity_mu/sigma.npy` saved; code computes from
  train trials only; deployment stats match session-3 `.npy` exactly.

### EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED

- **Exact numerical equivalence of the saved Phase-2 arrays to a fresh re-run**:
  The notebook outputs and artifacts exist, but the pipeline was not re-run in Stage 1
  and the notebook's own rebinning magnitude check shows a 98.33% relative count
  difference that was not asserted. The artifacts are internally consistent with the
  code's scaling convention, but a fresh re-run was not compared bit-for-bit.
- **Raw NWB target-unit provenance**:
  The official `FINAL_TARGET_UNITS_AUDIT` returned `RAW_ROOT_NOT_FOUND` (wrong path).
  In this audit, raw NWB attributes were read directly with `h5py` and show
  `monk_g` cursor unit `cm` and `monk_j` cursor unit `m`; this is direct evidence of
  mixed units, but the official audit artifact does not contain it.

### PARTIAL_OR_FAILED_EXECUTION

- **Rebinning magnitude check (Phase-2 cell 39)**:
  Printed max/mean relative count difference `0.9833368 / 0.9833348`; no assertion or
  correction. This is a completed diagnostic that revealed an unaddressed scaling
  defect (not a failed run, but a failed quality gate).
- **Final target-units audit**:
  `REPO/results/final_target_units_audit/FINAL_TARGET_UNITS_AUDIT.json` has
  `nwb_metadata_audit.status = RAW_ROOT_NOT_FOUND`; no NWB metadata rows were produced.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- Standalone Phase-2 script: none exists. Only notebook code is present.
- `kaggle_upload/neural-decoder-phase2/artifacts/` is a copy of the artifacts; its
  creation/upload process is not logged beyond file identity.

---

## 2. Phase 3/4 — continuous decoder benchmark

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **117-run benchmark outputs**:
  `PROJECT_ROOT/phase-3-4-models-outpus/phase3_4_benchmark_final/`.
  Evidence: 117 run directories (13 sessions × 9 models), each with `metrics.json`,
  `model.pt`, history, and prediction arrays; `all_experiments.csv` has 117 rows, all
  `status=complete`, protocol `phase3_4_final_v3_integrity_controls`;
  `failures.csv` empty; `final_acceptance.json` PASS; `prediction_integrity_audit.csv`
  has 117 rows and `prediction_exact_match=False` for all.
- **Metric arithmetic consistency**:
  Evidence: independent recomputation from saved `y_test_physical.npy` /
  `y_pred_physical.npy` for `monk_j/session3/TCN-V1` matches CSV metrics to ~1e-15;
  `paper_model_summary.csv` means match `all_experiments.csv` to <1e-15 for all 9
  models; `benchmark_rows_standardized.csv` matches r/R²/RMSE/MAE exactly.
- **Persistence and shuffled-input controls**:
  Evidence: `persistence_smoothness_audit.json` and
  `shuffled_input_control_summary.json` exist with values; code in notebook cells
  20–21. Scope is one audit session (`monk_j/session3`) and TCN-V1 only.
- **Mean Velocity constant-prediction diagnosis**:
  Evidence: `results/mean_velocity_diagnosis/` audits all 13 saved prediction pairs,
  confirms constant predictions in both axes and stored zero r; code `safe_r` in
  notebook cell 8 explains the zero mapping.

### EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED

- **Phase-3/4 notebook execution itself**:
  `phase3_4_FINAL_ready_to_commit.ipynb` has 0 outputs and all `execution_count=None`.
  The saved result bundle is consistent with the notebook code and config, but the
  notebook file is not an executed record. Execution is inferred from the output
  directory and `experiment_config.json` (Python 3.12.13, PyTorch 2.10.0+cu128, CUDA).
- **All 117 runs' raw prediction arrays**:
  Only one run was recomputed in this audit; the CSV-level integrity flags and
  `prediction_integrity_audit.csv` cover all 117, and summary means match, but a full
  per-run array recomputation of all 117 was not performed in Stage 1.
- **Latency provenance**:
  `device_latency_*` and `cpu_latency_*` are recorded per run with warm-up/iteration
  counts in config, but the Kaggle device/OS state is not logged in the result bundle
  beyond `device: cuda` and Python/PyTorch versions.

### PARTIAL_OR_FAILED_EXECUTION

- **Mean Velocity Pearson r in raw CSV**:
  `safe_r` maps zero-variance predictions to `0.0`; `all_experiments.csv` stores
  `r ≈ 3e-18` for Mean Velocity. Later diagnosis and paper tables correct this to N/A,
  but the raw CSV still contains the misleading zero.
- **`failures.csv`**:
  1 byte (empty) — no failed runs recorded; consistent with 117/117 complete.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- No standalone Phase-3/4 script exists; code is only in the notebook.
- `kaggle_upload/neural-decoder-phase3-4-results/` contains summary CSVs only; its
  upload/derivation is not logged.

---

## 3. Phase 5 — temporal-context and channel-reduction ablations

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **117 ablation runs**:
  `PROJECT_ROOT/phase5_research_experiments_bundle/` (= `REPO/results/phase5/`).
  Evidence: 117 `runs/**/metrics.json`, 117 `predictions/*.npz`, 117 run directories;
  `ablation_metrics.csv` has 117 rows, all `status=complete`; `ablation_failures.csv`
  empty; `phase5_acceptance.json` reports 117/117 completed, 39/39 context, 78/78
  channel subset, `all_planned_ablation_runs_completed=true`.
- **Prediction-to-metric consistency**:
  Evidence: all 117 NPZ files were recomputed against `ablation_metrics.csv`; max
  difference in mean r = `1.5e-9`, max difference in mean MAE = `4.8e-7`;
  `prediction_target_exact_match=False` for all.
- **Phase-2 artifact audit**:
  Evidence: `tables/phase2_artifact_audit.csv` has 13 sessions with all core checks
  true (shapes, finite samples, stats shapes, metadata row alignment, trial leakage).
- **Baseline diagnostics**:
  Evidence: `tables/baseline_diagnostics.csv` has 13 train-mean baseline rows
  (`deployable_baseline=True`) and 13 oracle lag-1 rows
  (`deployable_baseline=False`); `target_lag1_autocorrelation.csv` has 13 rows.
- **Session-level statistics**:
  Evidence: `temporal_context_statistics.csv`, `channel_reduction_statistics.csv`,
  `channel_subset_seed_variability.csv` contain means, bootstrap CIs (10,000 reps),
  paired t/Wilcoxon p-values, and Cohen's dz; code in
  `scripts/further_research_experiments.py` matches notebook 03 line-for-line.
- **Environment/config record**:
  Evidence: `environment_and_config.json` and `reproducibility_manifest.json` record
  Python 3.13.15, torch 2.11.0+cu128, Tesla T4, protocol, seeds, and Kaggle paths.

### EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED

- **Phase-5 notebook execution itself**:
  Notebook 03 has 1 cell, 0 outputs, `execution_count=None`. Execution is inferred from
  the complete bundle and matching script.
- **Existing Phase-3/4 benchmark audit inside Phase 5**:
  `tables/existing_benchmark_audit.json` reports
  `status=PASS_CSV_STRUCTURE_METRICS` but `raw_prediction_pairs_checked=0`; it only
  audited the summary CSV mounted on Kaggle, not raw prediction arrays.
- **Training wall-time / Kaggle latency provenance**:
  `training_wall_seconds` and `kaggle_device_batch1_latency_*` are recorded per run, but
  the Kaggle GPU state is not independently logged beyond environment JSON; these are
  explicitly marked as not deployment metrics.

### PARTIAL_OR_FAILED_EXECUTION

- **Protocol name vs implementation**:
  Protocol string `phase5_tcn_ablation_v1_context_channel_subject_session_holdout`
  suggests subject/session holdout, but the code uses the Phase-2 within-session
  trial-level train/val/test splits. This is a naming/interpretation defect, not a
  failed run.
- **`ablation_metrics_partial.csv`**:
  Present as an intermediate checkpoint file; final `ablation_metrics.csv` has all 117
  rows. Not a failure, but a duplicate/partial artifact.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- `scripts/further_research_experiments.py` is present and identical to notebook 03;
  it was not re-executed in Stage 1.
- `results/gap_closure_evidence.zip` contains derived paired comparisons and NWB target
  metadata, but the extraction script `nrd_close_three_gaps.py` was not re-run and the
  zip is not extracted in `results/`.

---

## 4. Deployment artifacts and ONNX/PyTorch parity

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **Deployment checkpoint provenance**:
  `deployment/model/tcn_v1.pt` has the same SHA-256 prefix (`a5f730d7989a0237`) and size
  (311,593 B) as
  `phase3_4_benchmark_final/runs/monk_j/sub-monk-j_ses-session3/TCN-V1/model.pt`.
- **Normalization statistics consistency**:
  All four `deployment/stats/*.bin` files equal Phase-2 `monk_j/session3` `.npy` stats
  with max difference 0.0.
- **Golden preprocessing/postprocessing consistency**:
  `input_normalized.bin` reconstructs from `input_counts.bin` and stats with max
  difference 0.0; `output_physical.bin` reconstructs from `output_normalized.bin` and
  velocity stats with max difference `3.7e-9`.
- **PyTorch vs ONNX parity (separate runtime benchmark)**:
  `results/system_benchmarks/20261010_121211/runtime/runtime_benchmark_summary.json`
  records 256 parity samples, normalized max abs error `7.15e-7`, physical max abs
  error `1.88e-8`, `pass=true`.
- **Deployment manifest**:
  `deployment/deployment_manifest.json` records model config, shapes, opset, and
  verification errors; consistent with code and stats.

### PARTIAL_OR_FAILED_EXECUTION

- **Final verification ONNX-vs-stored-golden check**:
  `results/final_verification_20261116_164552/onnx_golden_test.txt` shows the verifier
  passed batch 2368 to an ONNX model expecting batch 1 and got `INVALID_ARGUMENT`; the
  check is a WARN, not equivalence evidence. The separate 256-sample parity run is the
  valid parity evidence.
- **Deployment input contract**:
  `input_counts.bin` values are in `[0, 0.0099999895]`, i.e. Phase-2 scaled counts
  (`count × native_dt`), not integer spike counts. The manifest describes preprocessing
  as "raw spike counts"; this is misleading and must be corrected/documented.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- `export/export_deploy.py` is present; its export run is not logged with a timestamped
  log, but its outputs are consistent with the Phase-3/4 checkpoint and Phase-2 stats.
- `cpp/src/main.cpp` golden test and latency smoke test: source present; the root
  `cpp/CMakeLists.txt` is corrupted, so a fresh build was not verified in Stage 1.

---

## 5. Phase 8 and local system benchmarks

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **Local runtime benchmark (2026-10-10)**:
  `results/system_benchmarks/20261010_121211/runtime/` contains
  `runtime_benchmark_summary.json`, `latency_samples.csv`, `environment.json`,
  `pytorch_onnx_equivalence.json`; `SYSTEMS_BENCHMARK_REPORT.md` matches the JSON.
  Evidence includes host CPU model, OS, thread settings, warm-up 500, repeats 10,000,
  and timing boundary definitions.
- **30,000-cycle paced C++/ONNX UDP replay**:
  `results/system_benchmarks/20261010_121211/streaming/` contains
  `streaming_benchmark_summary.json`, `stream_log.csv`, `sender_timing.csv`,
  `resource_usage_samples.csv`, `cpp_server_summary.json`, and server workdir logs.
  Summary: 30,000 cycles, 0 missing/extra, contiguous sequence, source order exact,
  0 deadline misses over 20 ms, inference P50/P99 `710.9/1257.8 µs`, send-to-completion
  P50/P99 `902.7/1595.8 µs`, ~48.32 inferences/s.
- **Smoke streaming run**:
  `results/system_benchmarks/streaming_smoke_20261010_135327/` has 1200-cycle logs and
  summary; consistent with the benchmark harness.
- **Phase-8 demo stream log**:
  `results/phase8/stream_log.csv` has 1500 rows; predictions match
  `deployment/golden/stream_reference_prediction.npy` at the same `source_index` values
  with max abs difference `2.28e-8`; correlation with stored true velocity `0.9904`;
  `phase8_server_summary.json` reports 1500 packets, 0 bad, 0 deadline misses.

### EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED

- **Phase-8 interactive demo completeness**:
  `results/phase8/phase8_neural_stream_demo.mp4` is 258 bytes (not a usable video),
  `server.log` is 0 bytes, `phase8_summary.json` is absent, and file timestamps mix
  2026-10-05 and 2026-11-16. The stream log/server summary are usable, but the demo
  package is incomplete.
- **C++ rebuild**:
  `cpp/phase8/CMakeLists.txt` source is valid, but the cached `cpp/build_phase8/` tree
  contains stale placeholder paths and fails CMake regeneration. A clean build was not
  performed in Stage 1 (restriction: no compilation).
- **Phase-8 live runs**:
  `results/phase8_live_20261116_*` (7 directories) contain only chain-selection JSON/NPY
  files; no stream log, server log, or server summary. They are partial runs.

### PARTIAL_OR_FAILED_EXECUTION

- **Final verification C++ CMake rebuild**: FAIL (stale cache/placeholder path).
- **Final verification LaTeX asset check**: FAIL reported 16 missing references, but
  the referenced files exist under `paper_artifacts/figures` and
  `paper_artifacts/tables`; the checker appears not to honor `\graphicspath`/root
  resolution. `figure_includes.tex` is separately stale (references missing
  `figure_01_study_workflow.pdf`).
- **`scripts/run_phase8.sh`**: references missing `scripts/phase8_visualizer_v2.py`;
  stale/broken. `run_phase8_final.sh` is the working path.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- `scripts/benchmark_runtime.py`, `benchmark_streaming.py`, `stream_sender.py`,
  `phase8_protocol.py`, `make_final_report.py`, `run_system_benchmarks.sh`,
  `run_phase8_final.sh`, `cpp/phase8/stream_server.cpp` are present; they were not
  re-executed in Stage 1.
- `cpp/src/main.cpp` and `cpp/include/neural_decoder.hpp` are present; the main target
  cannot configure due to corrupted `cpp/CMakeLists.txt`.

---

## 6. Paper artifacts and manuscript

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- **Tables 02, 03, 04, 07, 08**:
  Values match source CSVs/JSONs:
  - Table 02 medians/IQRs match `all_experiments.csv`/`benchmark_rows_standardized.csv`.
  - Table 03 means ± SD match per-axis metrics in `all_experiments.csv`.
  - Table 04 median parameter counts and median R² match `all_experiments.csv`.
  - Table 07 matches `runtime_benchmark_summary.json`/`SYSTEMS_BENCHMARK_REPORT.md`.
  - Table 08 matches `streaming_benchmark_summary.json`/report.
- **Mean Velocity N/A handling**:
  `paper_artifacts_mean_velocity_validation.json` and
  `results/mean_velocity_diagnosis/` confirm constant predictions and N/A Pearson r.
- **Figure files**:
  `paper_artifacts/figures/figure_02`–`figure_08` (PDF/PNG/TIF) exist and are
  referenced by `main.tex`; `paper_artifacts/tables/table_01`–`table_08` exist.

### EXISTING_ARTIFACT_EXECUTION_NOT_FULLY_VERIFIED

- **Figure content vs source data**:
  File existence and table values were checked; the rendered figure contents were not
  visually inspected in Stage 1 (no image review).
- **Table 05/06 confidence intervals**:
  Means match Phase-5 tables, but CIs come from `create_paper_artifacts.py::ci95`
  (t-based interval), not the Phase-5 10,000-rep bootstrap CIs. Both are present and
  differ (e.g., 16-bin R² `[0.250,0.652]` vs `[0.286,0.625]`). This is a method
  inconsistency, not a failed computation.
- **`paper_artifacts_manifest.json`**:
  Records stale output directories (`figures/paper_artifacts`, `tables/paper_artifacts`)
  and parent absolute source paths; SHA-256 values cannot be rechecked from a clean
  repo without those parent files.
- **`main.tex` TCN architecture text**:
  Does not match code (says 64-dim 1×1 projection and dilations `{1,2,4,8,16}`; code has
  4 residual blocks sizes `(32,64,64,64)` dilations `[1,2,4,8]`, first conv C→32 k=3).
  This is a factual manuscript defect.
- **`main.tex` physical-unit statements**:
  The manuscript includes a caveat that target-unit provenance is unresolved, but
  Tables 02/03 still pool physical RMSE/MAE across `monk_g` (cm/s) and `monk_j` (m/s).
  The caveat does not fix the mixed-unit table values.

### PARTIAL_OR_FAILED_EXECUTION

- **`paper_artifacts/figures/figure_includes.tex`**:
  References `figure_01_study_workflow.pdf` (missing) and `figures/paper_artifacts/`
  paths (wrong location). Not used by `main.tex`, but stale.
- **`paper_artifacts/main_00.tex`**:
  Older variant; not authoritative.
- **Final verification LaTeX asset check**:
  FAIL due to path resolution; see above.

### SOURCE_PRESENT_EXECUTION_UNVERIFIED

- `create_paper_artifacts.py` is present; its generation run is recorded only by the
  manifest timestamp (2026-10-11), not by a full log.
- `paper_artifacts/Neural-Decoding-2.pdf` is a compiled artifact; its build command and
  LaTeX environment are not recorded.

---

## 7. Verification and audit artifacts

### HISTORICALLY_EXECUTED_WITH_EVIDENCE

- `results/final_verification_20261116_164552/` was generated by
  `nrd_final_verification.py`; contains report, `checks.csv` (29 PASS/7 WARN/2 FAIL),
  inventories, hashes, ONNX test log, manifest snapshot.
- `results/mean_velocity_diagnosis/` contains audit JSON/CSV and source rows.
- `results/scientific_evidence/` contains `evidence_inventory.json`,
  `nwb_timeseries_metadata.csv`, collected experiment files, and keyword/implementation
  hit logs.
- `results/gap_closure_evidence.zip` contains 8 derived files including
  `statistical_strength_report.txt`, `paired_model_comparisons_vs_TCN_V1.csv`,
  `nwb_target_series.csv`, and notebook cell dumps.

### PARTIAL_OR_FAILED_EXECUTION

- `results/final_target_units_audit/` failed to locate raw NWB
  (`RAW_ROOT_NOT_FOUND`) due to wrong path; its target-unit conclusion is unresolved.
- `results/final_verification_20261116_164552/` has 2 FAIL checks (LaTeX path check,
  CMake rebuild) and 1 ONNX WARN; see above.
- `results/phase8_live_*` are partial chain-selection runs.

### RECONSTRUCTED_OR_INFERRED

- The following are inferred by this audit from existing artifacts, not produced by an
  original logged run:
  - Raw NWB unit inconsistency (`monk_g` cm vs `monk_j` m) from `h5py` attribute reads.
  - Phase-2 rebinning scaling factor `≈ 1/native_rate` from code + notebook diagnostic
    output + golden input range.
  - Deployment golden normalization/denormalization consistency from direct array
    reconstruction.
  - Phase-3/4 and Phase-5 prediction-to-metric consistency from direct recomputation.
  - Paper table-to-source consistency from direct CSV comparison.
  - Phase-8 demo prediction-vs-reference parity from `stream_log.csv` and golden arrays.
- These reconstructions are based on existing files and are reproducible read-only
  checks; they are not new experimental results.

### PROPOSED_FUTURE_WORK

- Re-run Phase 2 with corrected unit conversion and count scaling; regenerate artifacts.
- Recompute physical metrics in a single unit (e.g., cm/s) or report per-subject units.
- Re-run Phase 3/4 and Phase 5 with corrected targets and verify all 117 runs.
- Rebuild C++ from a clean tree after fixing `cpp/CMakeLists.txt`; re-run golden and
  streaming benchmarks.
- Re-run ONNX-vs-golden single-window check with batch size 1.
- Re-run LaTeX build from repo root and fix stale `figure_includes.tex`/manifest paths.
- Add pinned dependencies, configs, docs, and path-parameterized scripts.
- Validate on an external dataset or additional sessions before any generalization
  claim.
- Complete or remove partial `results/phase8_live_*` and the 258-byte demo video.
- Reconcile paper CI method and `p99_ms` column provenance.
