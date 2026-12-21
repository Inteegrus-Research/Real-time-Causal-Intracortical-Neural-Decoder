# Environment Setup

Stage 2 did **not** install packages or modify the existing virtual
environment. The commands below are instructions for a future user.

## Recommended setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements/base.txt
pip install -e .
```

For tests and linting:

```bash
pip install -r requirements/dev.txt
```

## Historical environments

| Context | Recorded environment |
|---|---|
| Phase 2 notebook | Kaggle Python environment; outputs show execution. |
| Phase 3/4 | Python 3.12.13, PyTorch 2.10.0+cu128, CUDA. |
| Phase 5 | Python 3.13.15, PyTorch 2.11.0+cu128, Tesla T4 (Kaggle). |
| Local runtime benchmark | Python 3.11.14, PyTorch 2.14.1+cpu, ONNX Runtime 1.30.0, single thread. |
| Stage-2 host check | Python 3.x with numpy/pandas/scipy/sklearn/h5py/matplotlib; torch/onnx/onnxruntime/pynwb/pytest were missing. |

## Packages needed by stage

| Stage | Packages |
|---|---|
| Phase 2 | `dandi`, `pynwb`, `h5py`, `numpy`, `pandas` |
| Phase 3/4 | `torch`, `scikit-learn`, `numpy`, `pandas` |
| Phase 5 | `torch`, `scipy`, `numpy`, `pandas` |
| Deployment export | `torch`, `onnx`, `onnxruntime`, `numpy` |
| Streaming benchmark | `numpy`, C++ compiler, CMake, ONNX Runtime |
| Tests | `pytest` (standard library `unittest` also works) |

## C++ requirements

- CMake >= 3.20
- C++20 compiler
- ONNX Runtime headers and library
- Ninja or Make

The Phase-8 CMake file is copied from the original project. The original root
`cpp/CMakeLists.txt` was corrupted; a corrected but **uncompiled** version is
provided at `deployment/cpp/CMakeLists.txt`.

## GPU note

CUDA is optional. The package falls back to CPU. Training 117 models on CPU is
slow. Historical timings are not hardware-independent.
