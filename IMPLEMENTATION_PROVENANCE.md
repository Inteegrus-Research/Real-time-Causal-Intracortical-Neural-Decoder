# Implementation Provenance

This file records where each part of `public_repo/` came from. Reconstructed
code is never described as historically executed code.

## Categories

- **Historical executed source:** notebook cells or scripts that have saved
  execution evidence.
- **Historical source only:** source files copied from the original project.
- **Extracted:** logic moved from a historical notebook or script into a
  package module.
- **Reconstructed:** new orchestration, wrappers, corrections, documentation,
  or tests that did not exist in the original project.
- **Corrected but unexecuted:** a known defect was corrected in the new copy,
  but the correction was not run or validated.

## Package modules

| Module | Origin | Category |
|---|---|---|
| `src/neural_decoder/__init__.py` | New package metadata. | New |
| `src/neural_decoder/config.py` | New portable configuration loader. | Reconstructed |
| `src/neural_decoder/data/nwb.py` | `load_native_session` and `inspect_nwb` from Phase-2 notebook cells 14/30; discovery and DANDI command added. | Extracted + reconstructed |
| `src/neural_decoder/preprocessing/signals.py` | Phase-2 notebook cells 30, 33–37, 44, 47, 49, 51. | Extracted; `legacy_count_scaling` option is reconstructed |
| `src/neural_decoder/preprocessing/pipeline.py` | New orchestration around Phase-2 notebook cells 49–56. | Reconstructed |
| `src/neural_decoder/datasets/phase2.py` | `REQUIRED_ARTIFACTS`, discovery logic from Phase-3/4 notebook cells 4–6. | Extracted + reconstructed |
| `src/neural_decoder/models/tcn.py` | Phase-3/4 notebook cell 11; also used in Phase-5 script. | Extracted |
| `src/neural_decoder/models/baselines.py` | Phase-3/4 notebook cells 9–14 (MLP, GRU, LSTM, Transformer, TCN-Attention, Ridge wrapper, factory). | Extracted; fixed window default is parameterized |
| `src/neural_decoder/training/dataset.py` | Phase-3/4 notebook cells 8/17 and Phase-5 script dataset classes. | Extracted |
| `src/neural_decoder/training/loop.py` | Phase-3/4 notebook cells 3, 15, 16; ridge from cell 14. | Extracted; CPU-safe autocast branch added |
| `src/neural_decoder/training/benchmark.py` | Phase-3/4 notebook cells 17–19. | Extracted + reconstructed runner |
| `src/neural_decoder/evaluation/metrics.py` | Phase-3/4 notebook cell 8 and Phase-5 script metric functions. | Extracted; core metric arithmetic uses NumPy formulas instead of sklearn calls |
| `src/neural_decoder/analysis/statistics.py` | Phase-5 script `summarize_ci` and `paired_comparison`. | Extracted |
| `src/neural_decoder/analysis/phase5.py` | Phase-5 script model training, audit, latency, and run orchestration. | Extracted + reconstructed |
| `src/neural_decoder/deployment/contract.py` | New explicit deployment contract and golden checks. | Reconstructed |
| `src/neural_decoder/deployment/export.py` | Original `realtime-neural-decoder/export/export_deploy.py`. | Extracted; paths parameterized; manifest wording corrected |
| `src/neural_decoder/streaming/protocol.py` | Original `realtime-neural-decoder/scripts/phase8_protocol.py`. | Copied/extracted |
| `src/neural_decoder/utils/io.py` | New JSON/clean/hash helpers; JSON behavior resembles Phase-5 `write_json`. | Reconstructed |
| `src/neural_decoder/utils/manifest.py` | New artifact manifest builder/verifier. | New |

## Scripts

| Script | Origin | Category |
|---|---|---|
| `scripts/run_phase2_pipeline.py` | New CLI around extracted Phase-2 functions. | Reconstructed |
| `scripts/run_phase3_4_benchmark.py` | New CLI around extracted Phase-3/4 benchmark. | Reconstructed |
| `scripts/run_phase5_ablations.py` | New CLI around extracted Phase-5 script logic. | Reconstructed |
| `scripts/export_deploy.py` | New CLI around extracted export script. | Reconstructed |
| `scripts/build_artifact_manifest.py` | New CLI. | New |
| `scripts/verify_artifacts.py` | New CLI. | New |
| `scripts/stream_sender.py` | Original `scripts/stream_sender.py`; only the protocol import changed. | Historical source + import correction |
| `scripts/benchmark_streaming.py` | Original `scripts/benchmark_streaming.py`; protocol import and default server path changed. | Historical source + import/path correction |

## Historical files copied unchanged

- `notebooks/01_phase2_dandi_000404_data_pipeline.ipynb` (parent copy, byte-identical)
- `notebooks/02_phase3_4_continuous_decoder_benchmark.ipynb` (parent copy, byte-identical)
- `notebooks/03_phase5_ablation_robustness_experiments.ipynb` (parent copy, byte-identical)
- `deployment/cpp/include/neural_decoder.hpp`, `src/main.cpp`, `phase8/stream_server.cpp`, `phase8/CMakeLists.txt`
- `experiments/phase8/historical_cpp_CMakeLists.txt` (corrupt original root CMake preserved)
- `experiments/phase8/historical_scripts/benchmark_runtime.py`, `run_system_benchmarks.sh`, `run_phase8_final.sh`
- Selected tables, summaries, figures, deployment model/stats/golden files, and streaming evidence.

## Corrected but unexecuted

1. **`deployment/cpp/CMakeLists.txt`:** removes the corrupted shell fragments
   at lines 25–26 and links `onnxruntime::onnxruntime`. Not compiled.
2. **`deployment/deployment_manifest.json`:** corrects the preprocessing
   wording from "raw spike counts" to "historical Phase-2 scaled spike counts
   (count * native_dt)". Values are from the historical manifest. The original
   is kept as `deployment_manifest_historical.json`.
3. **`rebin_spike_counts(..., legacy_count_scaling=False)`:** optional
   reconstructed true-count scaling. Default remains historical.
4. **Streaming scripts:** import `neural_decoder.streaming.protocol` instead of
   a same-directory `phase8_protocol` file. Default server path points to
   `deployment/cpp/build_phase8/nrd_stream_server`. Not run.
5. **`evaluation.metrics.metrics`:** uses NumPy formulas for MAE/MSE/R² instead
   of sklearn calls. Expected to match the historical finite-value behavior; not
   checked against all 117 historical runs in Stage 2.

## Historical source not copied

- The stale/broken `scripts/run_phase8.sh`, `scripts/phase8_visualizer.py`,
  `scripts/phase8_visualizer_v2.py`, stale `figure_includes.tex`, older
  `main_00.tex`, and stale `paper_artifacts_manifest.json`.
- The corrupted original root `cpp/CMakeLists.txt` is preserved only under
  `experiments/phase8/`; the corrected copy is separate.
- The large 5.9 GB Phase-2 artifact bundle and 117 Phase-5 prediction NPZ files.
- The 258-byte demo video and partial `phase8_live_*` runs.

## Notebook cell provenance summary

- Phase 2: cells 14, 30, 33–37, 44, 47, 49, 51, 56 (code cell numbering from
  the notebook file). Notebook has saved outputs.
- Phase 3/4: cells 1–22 (config, dataset, metrics, models, training, latency,
  run, controls). Notebook has no saved outputs.
- Phase 5: single code cell, identical to the original
  `scripts/further_research_experiments.py`.
