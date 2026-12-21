# Release Checklist

Status: **DO NOT PUBLISH YET**. Complete every blocking item below, then repeat
the relevant checks. Do not mark an item complete unless the check was actually
run and its output was observed.

## 1. Code

- [ ] Create a standalone Git repository inside `public_repo/` (or move the
      folder out of `/home/keerthi_kumar`) before any `git add` or push.
- [ ] Run `git status --short` in the new repository and confirm only intended
      files are tracked.
- [ ] Verify `git check-ignore` does not exclude required deployment files,
      streaming evidence, tables, figures, notebooks, or C++ source.
- [ ] Create a clean virtual environment and run `pip install -r
      requirements/base.txt` and `pip install -e .`.
- [ ] Run all tests, including the three PyTorch tests that were skipped in
      Stage 3: TCN parameter count, all model output shapes, and causality.
- [ ] Run `python scripts/run_phase2_pipeline.py --help` and the other CLI
      `--help` checks in the installed environment.
- [ ] Verify `load_config()` works from a non-editable install, or document that
      editable install is required. Consider packaging `configs/`.
- [ ] Decide whether to restore the notebook's CUDA deterministic settings
      (`cudnn.benchmark=False`, `cudnn.deterministic=True`) in the reconstructed
      training code.

## 2. Data

- [ ] Download DANDI 000404 version `0.230605.2024` from the official source.
- [ ] Place the 13 NWB files under `data/raw/000404/` in the documented layout.
- [ ] Confirm the loader finds 13 files, 9 for `monk_g` and 4 for `monk_j`.
- [ ] Confirm raw cursor units from NWB metadata: `monk_g` cm, `monk_j` m.
- [ ] Do not commit `.nwb` files.

## 3. Dependencies

- [ ] Confirm Python, NumPy, pandas, SciPy, scikit-learn, matplotlib, h5py,
      PyNWB, DANDI, PyTorch, ONNX, ONNX Runtime versions in a lockfile or
      environment record.
- [ ] Confirm the package installs and imports without the source tree.
- [ ] Confirm optional C++ dependencies: CMake >= 3.20, C++20 compiler, ONNX
      Runtime headers and library.
- [ ] Confirm documentation states lower bounds are not strict historical pins.

## 4. Experiments

- [ ] Run a small Phase-2 check on one real NWB file and compare shapes,
      metadata, stats, and sample values with the historical specification.
- [ ] Run a Phase-3/4 smoke run with one session and two models; confirm outputs
      and integrity checks.
- [ ] Run a Phase-5 smoke run or audit only; confirm the expected run count and
      signatures.
- [ ] Decide whether to fix mixed target units before any full rerun.
- [ ] Decide whether to use legacy count scaling or the opt-in corrected scaling,
      and document the decision.
- [ ] Do not claim full 117-run reproduction until a clean full run is completed
      and compared with historical results.
- [ ] Confirm the Phase-3/4 and Phase-5 runners create the intended statistics
      tables and controls, or add the missing post-processing scripts.

## 5. Results

- [ ] Decide which derived results may be redistributed or remove them.
- [ ] Verify every included result file is in `results/manifests/artifacts.json`.
- [ ] Re-run `python scripts/verify_artifacts.py --manifest
      results/manifests/artifacts.json --root .` after all edits.
- [ ] Confirm no historical result was edited.
- [ ] Confirm tables and figures use a single CI method, or state the difference
      clearly in every affected artifact.
- [ ] Confirm physical RMSE/MAE values are not pooled across units.
- [ ] Confirm any duplicate historical files are intentional and documented.
- [ ] Confirm no `/kaggle/working/...` paths remain in files intended as clean
      publication metadata, or explain them as historical provenance.

## 6. Figures and tables

- [ ] Decide whether to include the paper-generation script. If yes, remove its
      stale absolute paths and verify it.
- [ ] Visually inspect every included PDF figure after a clean regeneration or
      at least confirm its title, axes, labels, and units.
- [ ] Verify Table 02/03/04/07/08 values against source CSVs/JSON.
- [ ] Reconcile Tables 05/06 CIs with Phase-5 bootstrap CIs or label the
      difference in the manuscript.
- [ ] Correct the manuscript TCN architecture description to match the code
      (4 residual blocks, sizes 32/64/64/64, kernel 3, dilations 1/2/4/8,
      dropout 0.1, 76,066 parameters for 21 channels, 61-bin receptive field).
- [ ] Correct manuscript statements about mixed target units.

## 7. Deployment

- [ ] Resolve the deployment layout: either keep `models/` and `normalization/`
      everywhere or restore `model/` and `stats/` everywhere. Do not leave
      historical scripts and C++ inconsistent.
- [ ] Fix or explicitly retire `deployment/cpp/src/main.cpp`, which ignores
      argument 8 and hard-codes `deployment/stats/velocity_sigma.bin`.
- [ ] Compile `deployment/cpp/CMakeLists.txt` (main target) from a clean build
      tree. Confirm `find_package(onnxruntime CONFIG REQUIRED)` works or update
      it to the Phase-8 find-path/find-library pattern.
- [ ] Compile `deployment/cpp/phase8/CMakeLists.txt` from a clean build tree.
- [ ] Run the C++ golden test against `deployment/golden/input_counts.bin` and
      `output_physical.bin`; confirm error is below the documented tolerance.
- [ ] Run ONNX export and ONNX Runtime parity checks with the target torch, onnx,
      and onnxruntime versions.
- [ ] Regenerate `stream_windows_counts.npy` or confirm the streaming benchmark
      cannot run without external data.
- [ ] Run a streaming smoke test and record limits: localhost only, one host,
      one model, one session, no acquisition hardware, no closed loop.
- [ ] Do not describe localhost offline or replayed inference as clinical or
      hardware real-time validation.

## 8. Documentation

- [ ] Re-check every documented command against actual CLI options after the
      environment is installed.
- [ ] Confirm paths in `docs/architecture.md`, `docs/deployment.md`,
      `docs/reproducing_experiments.md`, and `README.md` are consistent.
- [ ] Confirm the statements about the 144-entry manifest and 37 tests match the
      final repository.
- [ ] Confirm the repository status section still says the reconstructed package
      was not re-executed historically.
- [ ] Spell-check and ensure English is clear for an outside researcher.

## 9. Licensing

- [ ] Review DANDI 000404 data-use terms and record the exact terms or link.
- [ ] Determine whether model weights, normalization stats, golden tensors,
      result tables, figures, and streaming logs may be redistributed.
- [ ] If redistribution is not allowed, remove those files (or move them to an
      external location) and replace with download/regeneration instructions.
- [ ] Add a clear license scope file stating MIT applies to code only.
- [ ] Update `CITATION.cff` if the repository license scope changes.
- [ ] Confirm third-party licenses for ONNX Runtime and Python dependencies.
- [ ] Do not assume Kaggle CC0 metadata overrides DANDI terms.

## 10. Privacy and security

- [ ] Redact `keerthikumarkj` from `audit/PROJECT_FILE_MAP.md` and the two
      notebooks, or explicitly approve publication of that Kaggle account name.
- [ ] Confirm no local home paths, usernames, credentials, tokens, or private
      keys exist in tracked files.
- [ ] Confirm the six redacted result files and the two notebooks are handled
      consistently in the manifest and redaction note.
- [ ] Check `.gitignore` and run a secret scan before the first push.

## 11. Citation

- [ ] Confirm the manuscript title, authors, version, date, and repository URL
      in `CITATION.cff`.
- [ ] Add a repository URL and preferred citation only after publication is
      approved.
- [ ] Confirm `date-released` and version are correct.

## 12. GitHub publication

- [ ] Confirm final release status is no longer D.
- [ ] Decide repository visibility and license before creating the remote.
- [ ] Make one clean initial commit from the standalone repository.
- [ ] Confirm the repository contains no large generated files, caches, raw data,
      or unrelated home-directory files.
- [ ] Push only after the user explicitly approves.
- [ ] Do not force-push, rewrite original project history, or publish from the
      parent home repository.
