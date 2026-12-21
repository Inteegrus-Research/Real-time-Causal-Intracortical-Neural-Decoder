# Tests

Run without downloading data or training models:

```bash
python -m unittest discover -s tests -v
```

or, with pytest installed:

```bash
pytest
```

Tests cover pure Python/NumPy behavior that does not need the dataset. Model
and torch-dependent tests are skipped when `torch` is unavailable. The host
used for Stage 2 did not have `torch`, `onnx`, `onnxruntime`, `pynwb`, or
`pytest`; see `BUILD_REPORT.md` for which tests ran.
