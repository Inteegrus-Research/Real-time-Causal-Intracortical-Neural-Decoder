# Deployment Artifacts

| Path | Contents |
|---|---|
| `models/tcn_v1.pt` | PyTorch checkpoint matching the Phase-3/4 `monk_j/session3` TCN-V1 run. |
| `models/tcn_v1.onnx` | ONNX export (opset 18, input `[1,64,21]`, output `[1,2]`). |
| `normalization/*.bin` | Float32 normalization statistics. |
| `golden/` | Small golden tensors for normalization/denormalization checks. |
| `deployment_manifest.json` | Corrected manifest with the scaled-count input contract. |
| `deployment_manifest_historical.json` | Original manifest (contains misleading "raw spike counts" text). |
| `cpp/` | C++ source, Phase-8 CMake, and corrected main-target CMake (uncompiled). |

## Omitted

`golden/stream_windows_counts.npy` (about 12.7 MB) and the historical demo video
(258 bytes, unusable) are not included. The stream truth and reference arrays
are small and included for inspection.

## Verification

Run the pure-NumPy golden check:

```bash
python - <<'PY'
from neural_decoder.deployment.contract import verify_golden
print(verify_golden("deployment/golden", "deployment/normalization"))
PY
```

See `docs/deployment.md` for the tensor contract and build commands.
Redistribution rights for model/golden files are unresolved; see
`LICENSING_NOTES.md`.
