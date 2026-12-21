# Stage 1 Handover

Date: 2026-12-17. Scope: read-only forensic audit of
`~/Research/Real-time Causal Intracortical Neural Decoder/` and
`realtime-neural-decoder/`. Only `public_repo/audit/` was created. No original file was
modified, renamed, moved, or deleted. No notebook was executed, no model retrained, no
package installed, no C++ compiled, no dataset downloaded, no Git history changed.

---

## 1. What was inspected

### Directories and files

- Parent directory: 3 notebooks, `phase-2-datapipeline-outputs/`,
  `phase-3-4-models-outpus/`, `phase5_research_experiments_bundle/`, `kaggle_upload/`,
  3 zip archives, 2 tar backups, `venv/` (not modified), `.vscode/`.
- Repository: all tracked and ignored files under `realtime-neural-decoder/`:
  `notebooks/kaggle/`, `scripts/`, `cpp/`, `deployment/`, `export/`, `results/`,
  `paper_artifacts/`, `archive/`, `experiments/`, `README.md`, `CITATION.cff`,
  `LICENSE`, `.gitignore`, manifests.
- Git state: one commit `c9183db` (`Updated artifacts`), 135 tracked files; many
  evidence paths ignored by `.gitignore`.

### Notebooks

- Phase-2 notebook: all 61 cells and outputs (51 code cells; execution counts 1–50;
  no error outputs; final cell unexecuted).
- Phase-3/4 notebook: all 33 cells (31 code; 0 outputs; all execution counts None).
- Phase-5 notebook: 1 code cell (0 outputs; line-identical to
  `scripts/further_research_experiments.py`, 814 lines).
- Repo copies of all three notebooks are byte-identical to parent copies.

### Results and evidence

- Phase-2 artifacts: 171 files across 13 sessions; raw NWB files (13) read with `h5py`
  for unit/shape/rate checks; manifests and specification.
- Phase-3/4: `all_experiments.csv` (117×77), all 117 run directories, metrics,
  predictions, summaries, controls, acceptance, audits, figures.
- Phase-5: 117 run directories, 117 metrics JSONs, 117 prediction NPZs, all tables,
  figures, manifests, acceptance, baseline diagnostics.
- Deployment: manifest, ONNX/PT models, stats bins, golden inputs/outputs/stream arrays.
- System benchmarks: `results/system_benchmarks/20261010_121211/` runtime and streaming
  summaries/logs/environment; smoke run.
- Phase 8: `results/phase8/` and 7 `results/phase8_live_*` directories.
- Reports: `FINAL_VERIFICATION_REPORT.md`, `MEAN_VELOCITY_DIAGNOSIS.md`,
  `FINAL_TARGET_UNITS_AUDIT.md`, `SYSTEMS_BENCHMARK_REPORT.md`, `PHASE5_HANDOFF.md`,
  `PHASE3_4_HANDOFF.md`, `LOCAL_COPY_PROVENANCE.txt`.
- Paper: `main.tex`, `main_00.tex`, figures, tables, `references.md`,
  `paper_artifacts_manifest.json`, `paper_artifacts_mean_velocity_validation.json`,
  `Neural-Decoding-2.pdf`.
- Verification/audit outputs: `results/final_verification_20261116_164552/`,
  `results/mean_velocity_diagnosis/`, `results/final_target_units_audit/`,
  `results/scientific_evidence/`, `results/gap_closure_evidence.zip`.

### Read-only numerical checks performed

- Recomputed Phase-3/4 TCN-V1 `monk_j/session3` metrics from saved arrays; matched CSV.
- Recomputed `paper_model_summary.csv` means from `all_experiments.csv`; matched to
  <1e-15.
- Recomputed `benchmark_rows_standardized.csv` r/R²/RMSE/MAE against
  `all_experiments.csv`; matched exactly.
- Recomputed all 117 Phase-5 prediction NPZs against `ablation_metrics.csv`; max r diff
  `1.5e-9`, max MAE diff `4.8e-7`.
- Verified deployment `.pt` hash equals Phase-3/4 session-3 checkpoint; stats bins equal
  Phase-2 session-3 `.npy`; golden normalization/denormalization reconstruct.
- Verified Phase-8 demo `stream_log.csv` predictions against stored reference
  predictions (max abs `2.28e-8`) and truth (r `0.9904`).
- Read raw NWB HDF5 attributes with `h5py` for all 13 sessions to verify units and rates.
- Compared Phase-2 derived velocity statistics with raw `decoder_state` velocity for
  `monk_j/session3` and `monk_g/session0`.
- Compared paper tables 02–08 against source CSVs/JSONs and `create_paper_artifacts.py`
  logic.

---

## 2. What was verified

### Verified with direct evidence

1. **Phase-2 execution and artifacts**: 13 sessions processed; 50 executed code cells
   with outputs; 171 artifact files; trial-disjoint splits; 64-bin causal windows;
   train-only normalization; saved stats and metadata.
2. **Phase-3/4 benchmark completeness**: 117/117 runs complete, 9 models × 13 sessions,
   protocol `phase3_4_final_v3_integrity_controls`, empty failures, acceptance PASS,
   no exact target copying, metrics reproducible from saved predictions.
3. **Phase-5 ablation completeness**: 117/117 runs complete (39 context + 78 channel
   subset), 0 failures, predictions reproduce metrics, Phase-2 audit passes, session-
   level statistics present.
4. **Mean Velocity diagnosis**: constant predictions confirmed; Pearson r undefined;
   paper N/A handling correct; raw CSV still stores ~0 via `safe_r`.
5. **Deployment consistency**: PT checkpoint matches Phase-3/4 session-3 model; stats
   match Phase-2; golden preprocessing/postprocessing reconstruct; ONNX parity logged
   on 256 samples in runtime benchmark.
6. **Local runtime and streaming evidence**: runtime JSON/logs and 30,000-cycle
   streaming logs exist; 0 deadline misses; Table 07/08 match; host/thread/warm-up
   settings recorded.
7. **Paper table arithmetic**: Tables 02/03/04/07/08 match source data; Tables 05/06
   means match but CIs use a different method than Phase-5 bootstrap tables.
8. **Duplicate relationships**: repo notebooks = parent notebooks; repo `results/phase5`
   = parent bundle; `kaggle_upload` Phase-2 artifacts = parent Phase-2 artifacts.

### Verified defects / inconsistencies

1. **Mixed target units**: raw NWB shows `monk_g` cursor `cm` and `monk_j` cursor `m`;
   Phase-2 spec hard-codes `cm/s`; pooled physical RMSE/MAE mix units by 100×.
2. **Rebinning scaling**: Phase-2 rebinned counts are scaled by ~`1/native_rate`;
   notebook diagnostic shows 98.33% relative count difference; golden input max 0.01.
3. **Target definition**: velocity derived from cursor position differences, not
   `decoder_state` velocity; correlation ~0.54–0.59 in `monk_j/session3`.
4. **Manuscript TCN description**: wrong projection/dilations/residual details vs code.
5. **Broken root CMake**: `cpp/CMakeLists.txt` lines 25–26 corrupted; cached build trees
   stale/non-portable.
6. **Stale/broken scripts**: `run_phase8.sh` references missing visualizer v2;
   `phase8_visualizer.py` unused; `.bak` and `__pycache__` present.
7. **Missing repo files**: README references missing `configs/`, `docs/reproduction.md`,
   `requirements/*.txt`.
8. **Git ignores evidence**: deployment model/stats/golden, `results/phase5`,
   `results/phase8`, `results/system_benchmarks` are ignored by `.gitignore`.
9. **Partial artifacts**: Phase-8 demo video 258 bytes, empty server log, missing
   `phase8_summary.json`; 7 `phase8_live_*` dirs only chain metadata; official target-
   units audit `RAW_ROOT_NOT_FOUND`.
10. **Verification report caveats**: LaTeX asset FAIL appears to be a path-resolution
    issue (files exist; `main.tex` uses `\graphicspath`/root-relative inputs), but
    `figure_includes.tex` is genuinely stale; ONNX golden check WARN due to batch-shape
    misuse.

---

## 3. What remains unresolved

1. **Correct target units and regeneration**: need a decision on converting `monk_j`
   m→cm (or reporting per-subject units) and regenerating Phase-2/3-4/5 physical
   metrics, tables, and figures. This is the highest-priority scientific issue.
2. **Whether to fix the rebinning scaling** in Phase 2 and re-run all downstream
   training, or keep the current normalized representation and document the scaling
   contract. Current models are invariant to the constant scale, but stored arrays and
   deployment input semantics are not raw counts.
3. **Target series choice**: confirm whether position-derived velocity is intended or
   whether `decoder_state` velocity should be used; document the difference.
4. **Full per-run recomputation**: only one Phase-3/4 run was recomputed in this audit
   (all 117 Phase-5 predictions were recomputed). A full 117-run Phase-3/4 recomputation
   should be done in Stage 2 if time permits.
5. **Clean C++ build**: fix `cpp/CMakeLists.txt`, remove stale build trees, rebuild
   `nrd_stream_server` and `neural_decoder`, and re-run golden/streaming checks.
6. **ONNX single-window golden check**: run with batch size 1 to confirm stored golden
   equivalence.
7. **LaTeX build**: compile `main.tex` from repo root in a clean TeX environment; fix
   `figure_includes.tex` and manifest paths; correct TCN architecture text and mixed-unit
   tables.
8. **CI method reconciliation**: decide whether paper tables should use the Phase-5
   bootstrap CIs or the t-based CIs, and document.
9. **`benchmark_rows_standardized.csv` `p99_ms` column provenance**: it differs from
   `all_experiments.csv` `cpu_latency_p99_ms`; identify the source column before reuse.
10. **Phase-8 demo/live artifacts**: decide whether to complete, annotate as partial, or
    exclude the 258-byte video and `phase8_live_*` runs.
11. **Dependency pinning and path parameterization**: create requirements/config/docs
    and replace `/kaggle/...` and `<LOCAL_HOME>` paths.
12. **Licensing of derived data/model weights**: clarify DANDI dataset terms vs Kaggle
    CC0 metadata vs MIT code; decide what large artifacts to publish.

---

## 4. Recommended repository architecture for `public_repo/`

Do not copy the current repo wholesale. Recommended clean layout:

```text
public_repo/
├── README.md                     # honest scope, units, status, quick start
├── LICENSE                       # MIT for code; dataset terms note
├── CITATION.cff
├── requirements/
│   ├── base.txt                  # pinned/lower-bound Python deps
│   └── dev.txt
├── configs/
│   └── project_defaults.json     # paths, seeds, window, rates, deadlines
├── docs/
│   ├── reproduction.md           # DANDI download → Phase 2 → 3/4 → 5 → export → C++/stream
│   ├── data_contract.md          # exact artifact shapes, scaling, units, split rules
│   └── provenance.md             # link to audit/PROVENANCE.md
├── src/ or scripts/
│   ├── phase2_pipeline.py        # refactored from notebook 01 (path-parameterized)
│   ├── phase3_4_benchmark.py     # refactored from notebook 02
│   ├── phase5_ablations.py       # existing further_research_experiments.py cleaned
│   ├── export_deploy.py
│   ├── benchmark_runtime.py
│   ├── benchmark_streaming.py
│   ├── phase8_protocol.py
│   ├── stream_sender.py
│   ├── make_final_report.py
│   └── run_system_benchmarks.sh
├── notebooks/                    # historical records, clearly labeled
│   ├── 01_phase2_dandi_000404_data_pipeline.ipynb
│   ├── 02_phase3_4_continuous_decoder_benchmark.ipynb
│   └── 03_phase5_ablation_and_robustness_experiments.ipynb
├── cpp/
│   ├── CMakeLists.txt            # fixed
│   ├── include/neural_decoder.hpp
│   ├── src/main.cpp
│   └── phase8/{CMakeLists.txt,stream_server.cpp}
├── deployment/                   # small manifest + model/stats/golden if licensed
├── results/
│   ├── phase5/                   # compact tables/manifests/key predictions (or external)
│   ├── system_benchmarks/20261010_121211/  # logs/summaries/report
│   ├── mean_velocity_diagnosis/
│   ├── final_verification_20261116_164552/
│   └── phase8/                   # only if annotated as partial demo
├── paper_artifacts/              # cleaned main.tex, figures, tables, references
├── archive/                      # legacy visualizers/scripts, clearly non-primary
└── audit/                        # these Stage 1 reports
```

Rules for the clean repo:

- Do not commit raw NWB or 5.9 GB Phase-2 artifacts; provide DANDI download and
  generation instructions, plus checksums/manifests.
- If deployment model/stats/golden are included, adjust `.gitignore` explicitly and
  state licensing; they are small enough except `stream_windows_counts.npy` (~12.7 MB).
- Keep only one copy of each notebook/result; remove parent duplicates from the public
  tree.
- Replace all `/kaggle/...`, `/home/...`, and `<LOCAL_HOME>` paths with configurable
  arguments/env vars.
- Include a status/provenance table that distinguishes executed-with-evidence,
  artifact-only, source-only, partial, and future work.

---

## 5. Recommended Stage 2 implementation plan

Stage 2 should begin only after the user approves the scope. Suggested order:

1. **Freeze the audit baseline**: copy the five audit reports into the new repo; record
   source commit/hashes; do not modify original project.
2. **Resolve scientific blockers first**:
   - Decide and implement unit normalization (convert `monk_j` m→cm or report per-subject
     units); update Phase-2 spec/manifests and all physical metrics/tables/figures.
   - Decide whether to fix rebinning scaling and re-run Phase 2/3-4/5, or document the
     existing scaled-count contract. If re-running is out of scope, explicitly label
     stored arrays and deployment inputs as scaled counts.
   - Document target derivation (position difference vs `decoder_state` velocity).
3. **Refactor code**:
   - Extract Phase-2 and Phase-3/4 notebook code into path-parameterized scripts/modules
     without changing numerical behavior (unless unit fix is approved).
   - Keep `further_research_experiments.py` as Phase-5 script; add CLI/config.
   - Fix `cpp/CMakeLists.txt`; remove stale build trees; add clean build instructions.
   - Fix `run_phase8.sh` or remove it; keep `run_phase8_final.sh`; remove `.bak` and
     `__pycache__`.
4. **Add reproducibility scaffolding**:
   - `requirements/base.txt`, `requirements/dev.txt`, `configs/project_defaults.json`,
     `docs/reproduction.md`, `docs/data_contract.md`.
   - Add smoke tests for artifact shapes, trial leakage, normalization, golden
     normalization, and ONNX batch-1 parity.
5. **Clean results and paper artifacts**:
   - Deduplicate results; keep compact evidence and manifests; annotate partial Phase-8
     artifacts; remove 258-byte video or replace with a real recording.
   - Fix `paper_artifacts/main.tex` TCN description; fix `figure_includes.tex` and
     `paper_artifacts_manifest.json` paths; reconcile CI method and `p99_ms` column;
     regenerate tables/figures after unit fix.
6. **Re-verify**:
   - Run clean C++ build and golden/streaming smoke tests.
   - Run ONNX single-window golden check.
   - Compile `main.tex` from repo root.
   - Recompute all 117 Phase-3/4 and 117 Phase-5 metrics from saved predictions.
   - Produce a new verification report with honest PASS/WARN/FAIL.
7. **Public-release hygiene**:
   - Sanitize absolute paths; check `.gitignore`; decide artifact inclusion/licensing;
     ensure no raw dataset redistribution; update README claims to match evidence.

---

## 6. Explicit warnings for the next agent

1. **Do not trust the README's repository map or "execution records" claim.** Notebooks
   02 and 03 have no outputs; `configs/`, `docs/reproduction.md`, and `requirements/`
   do not exist; deployment payload and most results are git-ignored.
2. **Do not trust `FINAL_TARGET_UNITS_AUDIT` as complete.** It returned
   `RAW_ROOT_NOT_FOUND`; raw NWB units are mixed (`cm` vs `m`). This is the biggest
   scientific defect.
3. **Do not pool physical RMSE/MAE across subjects** until units are converted. r, R²,
   and normalized metrics are safe.
4. **Do not describe the stored "counts" as raw spike counts.** They are scaled by
   ~`1/native_rate`; deployment golden inputs confirm values ~0–0.01.
5. **Do not claim the C++ main target builds.** `cpp/CMakeLists.txt` is corrupted; only
   `cpp/phase8/CMakeLists.txt` is valid, and cached build trees are stale.
6. **Do not claim the Phase-8 demo is complete.** Video is 258 bytes, server log empty,
   summary missing, timestamps mixed; live runs are partial.
7. **Do not claim ONNX-vs-stored-golden equivalence from the final verification report.**
   That check failed due to batch-shape misuse; separate 256-sample parity evidence
   exists.
8. **Do not claim the LaTeX assets are missing.** The verification FAIL appears to be a
   path-resolution issue; files exist. But `figure_includes.tex` and manifest paths are
   genuinely stale.
9. **Do not claim the manuscript's TCN architecture description is correct.** It
   contradicts the code (dilations/projection/residual details).
10. **Do not treat Phase-5 protocol name `subject_session_holdout` as subject/session
    holdout.** It uses within-session trial splits.
11. **Do not claim cross-session/subject generalization, clinical/implant readiness, or
    closed-loop real-time performance.** The evidence supports session-specific offline
    decoding and a same-host CPU streaming demonstration only.
12. **Do not modify the original project or run expensive experiments in Stage 1.**
    Stage 2 must start only after explicit user approval; this handover stops at Stage 1.

---

## 7. Stage 2 readiness

Stage 2 can safely begin **after the user approves the scope**, with the caveat that
scientific blockers (mixed target units, count scaling contract, target definition) must
be resolved before regenerating or publishing physical-error results. The code and
artifact structure are sufficiently understood to plan a clean refactor, but the current
repository is not independently reproducible as-is and its headline physical-error
comparisons are not valid across subjects until units are fixed.
