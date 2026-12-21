# Scripts

Entry points:

| Script | Purpose | Stage-2 status |
|---|---|---|
| `run_phase2_pipeline.py` | NWB -> Phase-2 artifacts | Reconstructed; not run. |
| `run_phase3_4_benchmark.py` | 9-model benchmark | Reconstructed; not run. |
| `run_phase5_ablations.py` | 117 TCN-V1 ablations | Reconstructed; not run. |
| `export_deploy.py` | PT/ONNX + stats + golden export | Reconstructed; requires torch/onnx/ort. |
| `build_artifact_manifest.py` | Build artifact manifest | Implemented; run in Stage 2. |
| `verify_artifacts.py` | Verify manifest hashes | Implemented; run in Stage 2. |
| `stream_sender.py` | Historical replay sender | Copied; import path updated; not run. |
| `benchmark_streaming.py` | Historical streaming benchmark | Copied; import and server default updated; not run. |

Install the package first: `pip install -e .`.
