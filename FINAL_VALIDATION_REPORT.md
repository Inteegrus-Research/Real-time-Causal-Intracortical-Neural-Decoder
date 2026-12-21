# Stage 3 — Independent Scientific, Technical, and Reproducibility Validation

Date: 2026-12-18
Scope: `public_repo/` and its relationship to `realtime-neural-decoder/` and the
parent project. No notebook was run. No model was trained. No experiment was
re-run. No dataset was downloaded. No package was installed. No C++ was compiled
or benchmarked. No manuscript was edited. No Git push or publication was done.

## Final release status

**D — NOT READY — LICENSING OR DATA REDISTRIBUTION ISSUES**

The repository is structurally clear and the historical evidence is mostly
traceable. It is not cleared for public release because redistribution rights
for derived DANDI 000404 artifacts (model weights, normalization statistics,
golden tensors, derived tables, figures, and logs) remain unresolved. Significant
technical and scientific blockers also remain, listed in Section 9.

## 1. Independent review methodology

Checks were read-only or limited to safe edits inside `public_repo/`.

| Check | Result | Evidence |
|---|---|---|
| Original repository clean | PASS | `git -C realtime-neural-decoder status --short` empty; HEAD `c9183db Updated artifacts`; `git diff --stat` empty. |
| Stage 1 and Stage 2 reports parsed | PASS | Read `audit/`, `BUILD_REPORT.md`, `IMPLEMENTATION_PROVENANCE.md`, `REPRODUCIBILITY_STATUS.md`, `STAGE2_HANDOVER.md`, `README.md`, `docs/`, `LICENSING_NOTES.md`. |
| Python AST parse | PASS | 44 `.py` files parsed; 0 syntax errors. |
| Unit tests | PARTIAL | 37 tests run: 34 passed, 3 skipped because `torch` is absent. |
| Artifact manifest verification | PASS | 144 entries checked independently for path, size, and SHA-256; all matched. `scripts/verify_artifacts.py` returned PASSED. |
| Historical source hash comparison | PASS (with expected exceptions) | 123 non-redacted source files matched their original SHA-256; 6 redacted files differ by design. |
| Deployment golden check | PASS | Pure NumPy check: normalization max abs error `0.0`; denormalization `3.725290298461914e-09`; scaled-count max `0.009999989531934261`. |
| CLI help smoke checks | PARTIAL | Worked for Phase 2, manifest verify/build, `stream_sender.py`, `benchmark_streaming.py`. Failed for `export_deploy.py`, `run_phase3_4_benchmark.py`, `run_phase5_ablations.py` because `torch` is missing at import time. |
| Phase 2 rerun | NOT RUN | Requires DANDI 000404, `pynwb`, `h5py`, and new code execution. |
| Phase 3/4 rerun | NOT RUN | Requires Phase-2 artifacts and PyTorch/GPU budget. |
| Phase 5 rerun | NOT RUN | Requires Phase-2 artifacts and PyTorch/GPU budget. |
| ONNX export or ONNX Runtime check | NOT VERIFIED | `torch`, `onnx`, `onnxruntime` absent. Only historical parity evidence was inspected. |
| C++ build or benchmark | NOT RUN | Prohibited in Stage 3; static review only. |
| Streaming replay | NOT RUN | Large `stream_windows_counts.npy` omitted and C++ binary absent. |
| Manuscript/LaTeX check | NOT RUN | Out of Stage 3 scope. |

## 2. Repository structure review

- `public_repo/` contains 223 files and is about 13 MB before the four Stage 3
  reports were added. It has no `__pycache__`, `.pyc`, build tree, `.venv`,
  model archive, or raw NWB file.
- Layout is clear: `src/neural_decoder/`, `scripts/`, `configs/`, `docs/`,
  `notebooks/`, `results/`, `deployment/`, `experiments/`, `tests/`, `audit/`.
- No empty directories were found.
- Five duplicate-hash groups exist:
  1. `deployment/deployment_manifest_historical.json` =
     `results/summaries/deployment_manifest_pretty.json`.
  2. `results/summaries/SYSTEMS_BENCHMARK_REPORT.md` =
     `results/streaming/.../SYSTEMS_BENCHMARK_REPORT.md`.
  3. Two copies of `cpp_server_summary.json` in the benchmark tree.
  4. Two copies of the 30,000-row `stream_log.csv` in the benchmark tree.
  5. Two empty one-byte `failures.csv` files (expected for zero failures).
  Duplicates are documented historical copies, except the redundant copies
  increase repository size and should be explained or reduced.
- The large golden `stream_windows_counts.npy`, Phase-2 bundle, Phase-5
  prediction NPZs, demo video, and partial live-run directories are omitted as
  stated in the reports.
- **Git readiness issue:** `public_repo/` is not its own Git repository. It sits
  inside the home-directory repository rooted at `/home/keerthi_kumar`, which
  has unrelated unstaged deletions. Running `git add` or `git push` from
  `public_repo/` could affect the wrong repository. It must be initialized or
  moved as a standalone repository before publication.
- Original `realtime-neural-decoder/` is unchanged and clean at `c9183db`.

## 3. Scientific pipeline review

### 3.1 Phase 2 — data and preprocessing

Verified from the extracted code and notebook 01:

- `load_native_session` reads `behavior/spike_counts`, `cursor`,
  `decoder_state`, `update_bmi`, `te_num`, and trials. `decoder_state` and
  `update_bmi`/`te_num` are loaded but not used for the target.
- Target grid is 50 Hz (`0.02 s`); the pipeline keeps the historical
  overlapping-time logic, cursor linear interpolation, and position-difference
  velocity.
- Windows are trial-safe and causal: window length 64, ending at the target
  sample; no window crosses a trial boundary.
- Train/validation/test split is trial-disjoint 70/15/15 with seed 42.
- Normalization uses training trials only; short trials under 64 bins are
  dropped.
- Historical defects are preserved in defaults and documented:
  - mixed raw target units (`monk_g` cm/s, `monk_j` m/s) with no conversion;
  - rebinned values scaled by about `1/native_rate` and not raw spike counts;
  - target derived from position differences, not the provider's velocity;
  - `phase2_specification.json` records `unit_policy=legacy_no_conversion`.
- `--correct-count-scaling` is an opt-in reconstructed correction. It is not
  validated and does not fix target units or the target-series choice.
- Historical notebook 01 has saved outputs, but the new package and CLI were not
  executed on the raw data.

**Judgement:** the code matches the documented historical logic, and leakage
controls look correct. The resulting historical physical error numbers remain
scientifically invalid for cross-subject pooling.

### 3.2 Phase 3/4 — continuous decoding benchmark

- The 117 recorded runs are complete: 13 sessions × 9 models, unique keys, no
  exact target copying in `prediction_integrity_audit.csv`, zero failures.
- `TCN-V1` has the highest mean `physical_r_mean` (`0.6612`) followed by
  `TCN-Attention` (`0.6597`). This supports the choice as the primary candidate
  only narrowly; the documents correctly avoid claiming universal superiority.
- Model definitions and training logic in `src/neural_decoder/` were compared
  with notebook 02. Core structures and hyperparameters match.
- Training in the new package does not reproduce two notebook-level
  reproducibility settings: `torch.backends.cudnn.benchmark = False`,
  `torch.backends.cudnn.deterministic = True`, and CUDA TF32 configuration.
  This can change GPU reproducibility.
- The new runner writes per-run files, `all_experiments.csv`, and
  `failures.csv`. It does **not** reproduce the historical post-run controls,
  summary tables, prediction-integrity audit table, acceptance report, or
  paper artifacts. This limitation is now stated in
  `docs/phase3_4_benchmark.md`.
- Stage 1 recomputed one full run from saved arrays; Stage 3 did not recompute
  all 117 run directories because they are not included.

### 3.3 Phase 5 — ablations and robustness

- All 117 recorded runs are complete: 39 context runs and 78 channel-subset
  runs; no duplicate keys and zero failures.
- Independently checked mean values match the included statistics tables:
  - context r: 16 bins `0.6361`, 32 bins `0.6497`, 64 bins `0.6602`;
  - channel r at 64-bin reference: 100% `0.6602`, 50% `0.5520`,
    25% `0.4242`.
- The historical protocol string contains `subject_session_holdout`, but the
  implementation uses within-session trial splits. Documentation warns about
  this.
- The new Phase-5 runner trains the variants and writes
  `ablation_metrics.csv` and `phase2_artifact_audit.csv`. It does **not**
  regenerate the historical bootstrap/paired statistics tables, matrices,
  acceptance report, or figures. This is now stated in
  `docs/phase5_ablation_robustness.md`.
- Statistical caveats remain: session-level bootstrap CIs use 10,000 resamples;
  the main tables do not apply multiple-comparison correction; paper Tables
  05/06 use t-based CIs that differ from these bootstrap intervals.

### 3.4 Phase 8 — streaming and deployment

- The Python wire protocol matches the C++ struct layouts by static inspection:
  neural header 32 bytes, seed header 36 bytes, prediction packet 56 bytes.
- The C++ ring-buffer logic appears causal: seed loads 64 bins, push rotates one
  sample, inference uses oldest-to-newest order.
- Historical runtime and streaming summaries were inspected and agree with the
  README numbers: ONNX model p50/p99 `219.8/383.2 µs`; full pipeline
  `292.1/814.5 µs`; streaming 30,000 cycles, 0 misses, inference p50/p99
  `710.9/1257.8 µs`, send-to-completion `902.7/1595.8 µs`, 345 resets.
- These are historical measurements on one local host with localhost UDP. They
  are not hardware, implant, clinical, remote-network, or closed-loop evidence.
- The reconstructed export path and streaming benchmark default paths were
  corrected in Stage 3 to match the shipped `deployment/models/` and
  `deployment/normalization/` layout.
- Unresolved deployment defect: historical `deployment/cpp/src/main.cpp` ignores
  its eighth argument and hard-codes `deployment/stats/velocity_sigma.bin`;
  historical scripts also assume `deployment/model/` and `deployment/stats/`.
  That source was left unchanged for provenance and is documented in
  `docs/deployment.md`.
- No ONNX export, ONNX Runtime parity, C++ compile, or streaming execution was
  done in Stage 3.

## 4. Source code and CLI review

| Area | Finding |
|---|---|
| Package import | Core non-torch modules import successfully with `PYTHONPATH=src`. |
| Optional imports | Torch-dependent modules require `torch` at import time. CLI `--help` for Phase 3/4, Phase 5, and export fails on this host. |
| Config | `configs/project_defaults.json` parses and is portable. `DEFAULT_CONFIG_PATH` assumes the source-tree layout; a non-editable wheel does not include `configs/`, so `pip install .` without editable mode could break `load_config()`. Docs instruct `pip install -e .`. |
| Data schemas | `REQUIRED_ARTIFACTS` lists the 13 expected files; missing artifacts raise clear errors. |
| CLI wiring | Phase 2, verify, send, stream benchmark CLI help works. Export command path and deployment output layout were corrected in Stage 3. |
| Error handling | Shape, finiteness, exact-copy, and missing-file guards exist. |
| Seeds | Phase 3/4 uses stable per-run seeds; Phase 5 uses fixed seed. CUDNN deterministic flags from notebook 02 are not set in the new package. |
| Manifest verifier | Verifies path, size, and SHA-256; it does not validate `source_path` existence or semantic provenance. |
| Code comments | `export/export.py` and docs were updated to state reconstruction and unverified status. |
| C++ static review | Struct packing and protocol constants match. Historical `main.cpp` bug and hard-coded old paths remain. No compile. |

## 5. Results and artifact verification

- Manifest has 144 entries covering `results/`, `deployment/`, `notebooks/`, and
  `experiments/`; it does not list itself. All 144 file paths, sizes, and hashes
  matched independently.
- Manifest provenance categories: 75 historically executed with evidence, 37
  existing artifacts not fully verified, 21 reconstructed or inferred, 8 source
  present but execution unverified, 3 partial or failed.
- Manifest redistribution status: 125 `unresolved_derived_data`, 11
  `documentation_mit`, 8 `code_mit`.
- Stage 3 corrected 26 malformed system-benchmark `source_path` values
  (`system_benchmarks_20261010_121211` → `system_benchmarks/20261010_121211`)
  and set three reconstructed README `source_path` values to `null`. All named
  source paths now resolve; one descriptive string remains for the corrected
  CMake.
- Historical key hashes match the originals: all three notebooks,
  `all_experiments.csv`, `paper_model_summary.csv`, `ablation_metrics.csv`,
  `tcn_v1.pt`, and `tcn_v1.onnx`.
- Six redacted result files differ from originals as expected and contain
  placeholders, not local paths/user names.
- Selected README numbers and paper table values were checked against source
  CSV/JSON. Examples: `Mean Velocity` physical r is effectively zero/undefined;
  TCN-V1 table 02 median r `0.5557`, subset median params `79,010`; runtime and
  streaming values match the JSON evidence.
- Not fully traceable/regenerable from this repository alone:
  - all 117 Phase-3/4 run directories and controls;
  - all 117 Phase-5 prediction NPZ files;
  - paper figure/table generation (script excluded and had stale paths);
  - paper Tables 05/06 CI method differs from Phase-5 bootstrap tables;
  - historical figures were not viewed visually in Stage 3.

## 6. Deployment and golden checks

Pure-NumPy check on shipped files:

- stats shapes: neural `[21]`, velocity `[2]`;
- golden input counts `[64,21]`, normalized input `[64,21]`;
- golden normalized output `[1,2]`, physical output `[1,2]`;
- input normalization max abs error: `0.0`;
- output denormalization max abs error: `3.725290298461914e-09`;
- input scaled-count maximum: `0.009999989531934261`, confirming these are not
  raw integer counts;
- stream truth/reference arrays: `[2368,2]` float32.

Not verified: ONNX structural validity, PyTorch/ONNX Runtime parity, C++ golden
equivalence, corrected CMake compilation, streaming server execution.

## 7. Reproducibility assessment

**What is genuinely evidenced now:** original repository untouched; selected
historical artifacts present with matching hashes; manifest integrity; pure
Python/NumPy tests and golden arithmetic; historical result tables internally
consistent for checked quantities.

**What is reconstructed but not executed:** all new Python package modules, the
Phase-2 CLI, the Phase-3/4 runner, the Phase-5 runner, export script changes,
corrected deployment layout behavior, corrected CMake, and streaming script
path changes. These have static checks and unit tests only.

**What requires DANDI 000404:** Phase-2 preprocessing, all downstream training
and evaluation, deployment export regeneration, streaming golden arrays, and
paper artifact regeneration.

**What requires Kaggle or extra resources:** exact historical GPU training
environment, PyTorch/CUDA, full 117-run retraining, ONNX/ORT, C++ toolchain with
ONNX Runtime, and a Python environment with all dependencies.

**What has only historical execution evidence:** the 117 Phase-3/4 runs, the 117
Phase-5 runs, deployment export, the 30,000-cycle local streaming benchmark, and
paper tables/figures in `results/`.

**What is not verified:** package installation, full end-to-end Phase-2 run,
Phase-3/4 and Phase-5 re-execution, ONNX export/parity, C++ compilation, runtime
benchmark replay, streaming replay, figure visual appearance, and full
reproduction of paper artifacts.

## 8. Licensing, security, and privacy review

- Code `LICENSE` is MIT (copyright 2026 Inteegrus Research Lab); `CITATION.cff`
  declares MIT. No third-party source code was found copied into `src/`.
- Dataset DANDI 000404 is not included. Its own terms govern the raw data.
- Derived artifacts remain the main blocker: model weights, normalization stats,
  golden tensors, result tables, figures, and logs are marked
  `unresolved_derived_data`. Kaggle upload metadata claiming CC0 for processed
  bundles does not resolve the original dataset terms. The broad MIT
  `LICENSE` and `CITATION.cff` do not state that they exclude these files.
- Personal/Kaggle identifier exposure remains outside the six redacted result
  copies:
  - `audit/PROJECT_FILE_MAP.md` contains `keerthikumarkj` (2 occurrences);
  - `notebooks/02_phase3_4_continuous_decoder_benchmark.ipynb` contains
    `keerthikumarkj` (1 occurrence);
  - `notebooks/03_phase5_ablation_robustness_experiments.ipynb` contains
    `keerthikumarkj` (2 occurrences).
  The notebooks were kept byte-identical to history. Before public release,
  redact these or explicitly accept publishing the Kaggle account name.
- Historical result files also retain `/kaggle/working/...` paths, e.g.
  `results/tables/phase5/ablation_metrics.csv` and `run_summary.json`. These are
  not local home paths but are machine-specific metadata.
- No API keys, tokens, passwords, private keys, or credentials were found.
- Large files are limited: about 13 MB total; four streaming CSV files are
  between 1.4 MB and 2.8 MB. No raw data are included.
- `.gitignore` has explicit re-inclusion rules for selected deployment and
  streaming evidence. Because `public_repo/` is inside another Git worktree,
  those rules and the repository boundary must be confirmed after creating a
  standalone repository.

## 9. Critical findings (ordered)

1. **Licensing blocker (D):** derived model/golden/result redistribution is
   unresolved; the repository is not legally cleared for public release.
2. **Mixed target units:** historical physical RMSE/MAE and paper values mix
   cm/s and m/s across subjects. Normalized/r/R² metrics are safe; physical
   error comparisons are not. No corrected unit pipeline exists.
3. **Count-scaling defect preserved:** stored counts and deployment inputs are
   scaled by about `1/native_rate`. The opt-in correction is unvalidated.
4. **Reconstructed pipeline never executed:** package, CLIs, new export layout,
   and corrected CMake are untested end to end. Model tests were skipped because
   `torch` is absent.
5. **Privacy identifier remains:** `keerthikumarkj` appears in two historical
   notebooks and the audit file map.
6. **Deployment path/provenance mismatch and C++ bug:** shipped layout is
   `models/`/`normalization/`; historical scripts and `main.cpp` use
   `model/`/`stats/`. `main.cpp` ignores its eighth argument and hard-codes a
   velocity-sigma path. New export/streaming defaults were corrected in Stage 3
   but remain unverified.
7. **Paper/statistics regeneration incomplete:** Phase-3/4 and Phase-5 runners
   do not regenerate the historical statistical tables, controls, acceptance
   reports, or figures. No paper artifact script is included.
8. **Repository boundary:** `public_repo/` is not a standalone Git repository;
   parent Git status contains unrelated deletions.
9. **Manuscript issues remain:** wrong TCN architecture description in the
   original manuscript and mixed-unit tables; tables 05/06 use t-based CIs while
   Phase-5 uses bootstrap CIs. Not edited in Stage 3.
10. **Smaller code/docs issues:** Phase-3/4 new training code omits CUDA
    deterministic flags from notebook 02; `configs/` is not packaged for a
    non-editable wheel; manifest verifier does not check source paths; several
    historical duplicate files remain.

## 10. Remaining blockers before public release

- Obtain and document permission or a clear legal decision for every derived
  artifact, or remove derived model/golden/result files and point to an external
  location with instructions.
- Add an explicit license scope statement separating MIT code from DANDI-derived
  data/artifacts; update `CITATION.cff` if needed.
- Redact `keerthikumarkj` from notebooks and audit, or get explicit approval to
  publish it.
- Create a standalone Git repository at `public_repo/` and verify tracked files
  with the ignore rules; do not commit from the parent home repository.
- Resolve the deployment layout and fix/retest C++ `main.cpp` and the corrected
  CMake before claiming deployment reproducibility.
- Correct mixed target units and decide whether to regenerate historical
  physical-error tables/figures. Until then, state that pooled physical errors
  are not comparable.

## 11. Stage 3 corrections made inside `public_repo/`

All edits are documentation/metadata or reconstructed-path corrections. No
historical result file, notebook, model, or original repository file was
modified.

1. `results/manifests/artifacts.json`: corrected 26 malformed
   `system_benchmarks_...` source paths to the real
   `results/system_benchmarks/20261010_121211/...` paths; set `source_path` to
   `null` for three reconstructed README files. Manifest hashes still pass.
2. `src/neural_decoder/deployment/export.py`: changed reconstructed export
   output directories from `model/`/`stats/` to `models/`/`normalization/` so
   they match the shipped deployment tree and `.gitignore`.
3. `scripts/benchmark_streaming.py`: changed default stats/model lookup from
   `stats/`/`model/` to `normalization/`/`models/`. Not run.
4. `README.md`, `docs/reproducing_experiments.md`, `STAGE2_HANDOVER.md`: fixed
   the export example run directory to
   `results/phase3_4_rerun/runs/monk_j/sub-monk-j_ses-session3/TCN-V1`; warned
   that exporting to `deployment` replaces shipped historical files.
5. `BUILD_REPORT.md`, `REPRODUCIBILITY_STATUS.md`, `STAGE2_HANDOVER.md`:
   corrected manifest entry count from 143 to 144.
6. `docs/architecture.md`: corrected module paths to
   `src/neural_decoder/...`.
7. `docs/phase3_4_benchmark.md`, `docs/phase5_ablation_robustness.md`: stated
   which historical summary/statistics/control/figure outputs the new runners do
   not regenerate.
8. `docs/deployment.md`: documented the historical C++ `main.cpp` argument and
   path defect.
9. Added the four Stage 3 reports: this file, `RELEASE_CHECKLIST.md`,
   `FINAL_REPOSITORY_SUMMARY.md`, and `STAGE3_HANDOVER.md`.

## 12. Verdict by area

| Area | Status |
|---|---|
| Historical artifact traceability | PARTIAL — strong for included files; incomplete for excluded bundles and paper generation. |
| Scientific validity of cross-subject physical errors | FAIL — mixed units; documented but unresolved. |
| Causal window/split logic | PASS for static code and historical metadata. |
| New Python implementation executed | NOT VERIFIED — only static/unit checks. |
| ONNX/C++/streaming runtime | NOT VERIFIED — historical evidence only. |
| Licensing and redistribution | FAIL — release blocked. |
| Privacy | PARTIAL — six files redacted; Kaggle username remains elsewhere. |
| GitHub publication readiness | NOT READY — licensing, repo boundary, privacy, and technical checks remain. |
