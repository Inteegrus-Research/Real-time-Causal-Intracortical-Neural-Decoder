# Troubleshooting

## `ModuleNotFoundError: torch`, `onnx`, `onnxruntime`, or `pynwb`

Install the base requirements in a clean environment. Stage 2 did not install
them. `requirements/base.txt` lists lower bounds, not a lockfile.

## Phase-2 artifact root not found

Pass the path explicitly:

```bash
python scripts/run_phase3_4_benchmark.py \
  --phase2-root /path/to/neural_decoder/artifacts
```

Each session directory must contain the 13 files listed in
`neural_decoder.datasets.phase2.REQUIRED_ARTIFACTS`.

## `pynwb` cannot read an NWB file

Use a compatible `pynwb`/`h5py` pair. Check the file with `h5ls` if needed.
Do not edit raw NWB files.

## C++ build fails after copying the repository

The original cached build trees are not portable. Remove any copied
`build_phase8` directory and configure a fresh build:

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

The corrected main-target CMake at `deployment/cpp/CMakeLists.txt` was not
compiled in Stage 2. If `find_package(onnxruntime CONFIG REQUIRED)` fails, set
`ONNXRUNTIME_DIR` or use the `find_path`/`find_library` style in the Phase-8
CMake.

## Streaming scripts cannot find `stream_windows_counts.npy`

The large golden array is omitted because of size and unresolved redistribution
terms. Regenerate it with `scripts/export_deploy.py` using the Phase-2 and
Phase-3/4 artifacts.

## `stream_sender.py` or `benchmark_streaming.py` cannot import the protocol

Install the package (`pip install -e .`) or set `PYTHONPATH=src`. The scripts
import `neural_decoder.streaming.protocol`.

## `verify_artifacts.py` fails

The manifest records exact SHA-256 and size. A mismatch means a tracked file
changed or was converted (for example, line endings). Rebuild the manifest only
if you intentionally changed files.

## `pytest` is missing

Stage-2 host had no `pytest`. The tests use standard `unittest` and can run with:

```bash
python -m unittest discover -s tests -v
```

## Physical RMSE/MAE look inconsistent across subjects

This is expected with the historical pipeline: `monk_g` is in `cm/s` and
`monk_j` in `m/s`. See `docs/limitations.md`. Do not average or compare these
values across subjects until units are fixed.
