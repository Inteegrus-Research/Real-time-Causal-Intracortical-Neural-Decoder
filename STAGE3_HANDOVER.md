# Stage 3 Handover

Date: 2026-12-18
Scope: independent validation of `public_repo/`. Stage 3 is complete. Nothing
was published, pushed, compiled, trained, or installed. The original
`realtime-neural-decoder/` repository is untouched and clean at `c9183db`.

## 1. Final release status

**D — NOT READY — LICENSING OR DATA REDISTRIBUTION ISSUES**

Technical and scientific blockers also remain, especially mixed target units and
the unexecuted reconstructed pipeline.

## 2. What was verified

- Original repository unchanged; Git status clean.
- 223 files, about 13 MB before the four Stage 3 reports; no caches, raw data,
  build trees, or empty directories.
- AST parse: 44 Python files, 0 errors.
- Unit tests: 37 run, 34 passed, 3 skipped because PyTorch is missing.
- Manifest: 144 entries; all paths, sizes, and SHA-256 values match.
- Key original hashes match: three notebooks, `all_experiments.csv`,
  `paper_model_summary.csv`, `ablation_metrics.csv`, `tcn_v1.pt`,
  `tcn_v1.onnx`.
- Golden check: input normalization error `0.0`; output denormalization
  `3.725290298461914e-09`; scaled-count maximum `0.009999989531934261`.
- Historical Phase-3/4: 117/117 complete, 13 sessions × 9 models, unique keys,
  zero exact target copies, zero failures.
- Historical Phase-5: 117/117 complete, 39 context and 78 channel runs, unique
  keys, zero failures. README context/channel means match the statistics tables.
- Historical runtime/streaming evidence matches the README numbers; timing
  definitions and single-host limits are documented correctly.
- Paper table numbers checked for Tables 02/03/04/07/08; Tables 05/06 means match
  but use t-based CIs while Phase-5 tables use bootstrap CIs.

## 3. What is not verified

- Package installation and full end-to-end Phase-2/3/4/5 execution.
- PyTorch model tests (3 skipped).
- ONNX export, ONNX structural validation, and ONNX Runtime parity.
- C++ main and Phase-8 compilation and execution.
- Streaming replay and runtime benchmark rerun.
- Full 117-run Phase-3/4 recomputation (run directories not included).
- Figure visual inspection.
- Paper artifact regeneration.

## 4. Critical findings

1. **Licensing blocker:** 125 of 144 manifest entries are marked
   `unresolved_derived_data`. DANDI 000404 and derived model/golden/result
   redistribution terms are unresolved. Public release is blocked.
2. **Mixed target units:** `monk_g` uses cm/s and `monk_j` uses m/s; no
   conversion is applied. Pooled physical RMSE/MAE are not comparable.
   Normalized metrics, r, and R² remain usable.
3. **Count scaling:** stored counts and deployment inputs are scaled by about
   `1/native_rate`, not raw integer counts. The opt-in correction is unvalidated.
4. **Unexecuted reconstructed code:** new package, CLIs, export layout, and
   corrected CMake were not run. Torch-dependent tests were skipped.
5. **Privacy identifier remains:** `keerthikumarkj` appears in
   `audit/PROJECT_FILE_MAP.md` (2 occurrences) and notebooks 02 (1) and 03 (2).
6. **Deployment mismatch:** historical C++ `main.cpp` ignores its eighth argument
   and hard-codes `deployment/stats/velocity_sigma.bin`; historical scripts use
   `deployment/model/` and `deployment/stats/` while the shipped tree uses
   `deployment/models/` and `deployment/normalization/`.
7. **Missing paper/statistics regeneration:** new Phase-3/4 and Phase-5 runners
   do not reproduce post-run controls/statistics tables/acceptance/figures.
8. **Git boundary:** `public_repo/` is not a standalone repository. It is inside
   the home repository at `/home/keerthi_kumar`, which has unrelated deleted
   files. Create a standalone repository before publishing.

## 5. Stage 3 corrections made

- Fixed 26 malformed system-benchmark `source_path` values in
  `results/manifests/artifacts.json`; set three reconstructed README source
  paths to `null`.
- Changed reconstructed `src/neural_decoder/deployment/export.py` output paths to
  `models/` and `normalization/` to match the shipped tree.
- Changed `scripts/benchmark_streaming.py` default paths to `models/` and
  `normalization/`.
- Fixed export command run-directory paths in `README.md`,
  `docs/reproducing_experiments.md`, and `STAGE2_HANDOVER.md`; added a warning
  that exporting to `deployment` replaces shipped files.
- Corrected manifest count from 143 to 144 in `BUILD_REPORT.md`,
  `REPRODUCIBILITY_STATUS.md`, and `STAGE2_HANDOVER.md`.
- Fixed module paths in `docs/architecture.md`.
- Documented runner output limits in `docs/phase3_4_benchmark.md` and
  `docs/phase5_ablation_robustness.md`.
- Documented the C++ `main.cpp` defect in `docs/deployment.md`.
- Added `FINAL_VALIDATION_REPORT.md`, `RELEASE_CHECKLIST.md`,
  `FINAL_REPOSITORY_SUMMARY.md`, and this handover.

No historical result, notebook, model, or original repository file changed.

## 6. Exact next actions before GitHub publication

1. Resolve DANDI 000404 and derived-artifact licensing; remove or relocate
   derived files if redistribution is not allowed; add a clear license scope
   statement separating code from data-derived artifacts.
2. Redact `keerthikumarkj` from notebooks and audit, or explicitly approve
   publishing that account name.
3. Initialize a standalone Git repository inside `public_repo/`; verify `.gitignore`
   and tracked file list. Never commit from the parent home repository.
4. Decide the single deployment layout and update historical scripts, C++ source,
   docs, tests, and manifest together.
5. Fix `deployment/cpp/src/main.cpp` argument/path handling.
6. Create a clean environment, install dependencies, run all tests including
   PyTorch tests, and execute Phase-2/3/4/5 smoke tests.
7. Compile both C++ targets from clean build trees; run golden and ONNX parity
   checks; run a streaming smoke test after regenerating stream golden arrays.
8. Repeat manifest verification and update all status reports.
9. Only then change release status and publish, with explicit user approval.

## 7. Exact next actions before finalizing the paper

1. Convert target units to a common unit or report physical errors separately by
   subject; regenerate affected tables and figures.
2. Decide whether to use historical scaled counts or true counts; document the
   contract and confirm deployment input units.
3. Correct the manuscript TCN architecture description to match the code
   (4 residual blocks, sizes 32/64/64/64, kernel 3, dilations 1/2/4/8, dropout
   0.1, 76,066 parameters for 21 channels, 61-bin receptive field).
4. Reconcile Tables 05/06 t-based CIs with Phase-5 bootstrap CIs and document the
   chosen method; consider multiple-comparison correction.
5. State clearly that results are session-specific, localhost CPU streaming is
   not clinical/hardware real-time validation, and controls cover only one
   session and one model where applicable.
6. Ensure every paper figure and table has a reproducible source script and
   traceable data path.

## 8. Commands used in Stage 3

```bash
# Original repository state
git -C realtime-neural-decoder status --short
git -C realtime-neural-decoder log -1 --oneline

# Syntax and tests
python3 -c "import ast, pathlib; ..."   # 44 files, 0 errors
cd public_repo
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -q

# Manifest verification
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 scripts/verify_artifacts.py \
  --manifest results/manifests/artifacts.json --root .

# Independent hash/size and golden checks used NumPy/pandas/hashlib only.
```

Do not start another stage or publish anything without explicit user approval.
