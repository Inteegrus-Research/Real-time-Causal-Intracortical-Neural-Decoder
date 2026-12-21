# Licensing and Redistribution Notes

## Verified

- The original repository `realtime-neural-decoder/` contains an MIT license
  file with copyright "2026 Inteegrus Research Lab". The same `LICENSE` is
  copied to this repository for the code.
- `CITATION.cff` in the original repository declares license MIT and version
  1.0.0. It is copied unchanged.

## Unresolved

1. **DANDI 000404 data:** the raw dataset is not included. It is governed by
   the dataset's own distribution terms. Do not redistribute raw NWB files from
   this repository.
2. **Derived artifacts:** the model weights (`deployment/models/`), normalization
   statistics, golden tensors, selected prediction arrays, tables, and figures
   were created from DANDI 000404 data. The original Kaggle upload metadata
   declared `CC0-1.0` for processed bundles, but that does not override the
   original dataset terms. Redistribution rights for these derived files are
   **unresolved**.
3. **Third-party code:** the package uses standard open-source dependencies
   (NumPy, pandas, SciPy, scikit-learn, matplotlib, h5py, PyNWB, DANDI, PyTorch,
   ONNX, ONNX Runtime). Their own licenses apply when installed. No third-party
   source code was copied into `src/`.
4. **C++ ONNX Runtime:** the server links against ONNX Runtime; its license is
   separate and applies to any build or binary.

## Personal paths and identifiers

Six historical result files that contained local user paths or a Kaggle
username were copied as clearly labelled redacted copies with placeholders;
see `results/REDACTION_NOTE.md`. The original files remain in the parent
project and were not modified. The Stage-1 audit reports in `audit/` are
preserved as historical documents and may mention repository or Kaggle names
in their description of the original project.

## Recommendation

Treat the repository as **not yet cleared for public release** until the
dataset and derived-artifact redistribution terms are reviewed. If the terms
do not allow redistribution of the model/golden files, remove them or point to
an external download and keep only code, documentation, and small summary
tables.
