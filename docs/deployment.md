# Deployment

## Model contract

The deployed model is TCN-V1 for `monk_j/session3` with 21 channels.

| Tensor | Shape | Meaning |
|---|---|---|
| Input | `[1, 64, 21]` | 64 causal bins, 21 channels, normalized scaled counts |
| Output | `[1, 2]` | normalized `[vx, vy]` velocity |

- ONNX input name: `input`
- ONNX output name: `velocity`
- Opset: 18
- Parameters: 76,066
- Receptive field: 61 bins (1.22 s at 50 Hz)

## Input contract warning

The server expects the historical Phase-2 **scaled counts**, in the stored
golden range of about `0` to `0.01`. It does **not** accept raw integer spike
counts without rescaling.

Preprocessing:

```text
sqrt(max(count, 0)) -> (x - neural_mu) / neural_sigma
```

Postprocessing:

```text
pred_physical = pred_norm * velocity_sigma + velocity_mu
```

The corrected manifest is `deployment/deployment_manifest.json`. The historical
manifest is kept as `deployment/deployment_manifest_historical.json` because it
used the misleading phrase "raw spike counts".

## Golden vectors

- `deployment/golden/input_counts.bin`: first test window in scaled-count space.
- `deployment/golden/input_normalized.bin`: expected normalized input.
- `deployment/golden/output_normalized.bin`: expected normalized output.
- `deployment/golden/output_physical.bin`: expected physical output.
- `deployment/golden/stream_true_velocity.npy`: small stream truth array.
- `deployment/golden/stream_reference_prediction.npy`: small stream reference.
- `stream_windows_counts.npy` (about 12.7 MB) is omitted; regenerate it with
  `scripts/export_deploy.py` if you have the Phase-2 artifacts.

The Stage-1 checks found that the golden normalization reconstructs with max
abs error `0.0` and denormalization with max abs error about `3.7e-9`.

## ONNX validation

`scripts/export_deploy.py` verifies:

1. checkpoint matches the saved first-window Phase-3/4 prediction (`< 1e-5`);
2. ONNX structure check passes;
3. ONNX Runtime matches PyTorch on 8 windows (`< 1e-5`);
4. golden normalization/denormalization reconstructs (`< 1e-5`);
5. parameter count is 76,066.

The separate runtime benchmark records 256-sample parity: normalized max abs
error `7.15e-7`, physical max abs error `1.88e-8`, pass.

## C++ source layout

```text
deployment/cpp/
├── CMakeLists.txt          # corrected, reconstructed, uncompiled
├── include/neural_decoder.hpp
├── src/main.cpp
└── phase8/
    ├── CMakeLists.txt      # historical valid Phase-8 CMake
    └── stream_server.cpp
```

The original root `cpp/CMakeLists.txt` is corrupted at lines 25–26. It is
preserved at `experiments/phase8/historical_cpp_CMakeLists.txt`. The corrected
`deployment/cpp/CMakeLists.txt` links `onnxruntime::onnxruntime` and was **not**
compiled in Stage 2.

## Build and run (not verified in Stage 2)

```bash
cmake -S deployment/cpp/phase8 -B deployment/cpp/build_phase8
cmake --build deployment/cpp/build_phase8
```

Run the server with the model, 21 channels, UDP ports, and four normalization
files. See `deployment/cpp/phase8/stream_server.cpp` for argument order and
`experiments/phase8/historical_scripts/run_phase8_final.sh` for the historical
launch sequence.

The copied historical `deployment/cpp/src/main.cpp` has a known defect: it
counts eight input arguments but ignores the eighth path and hard-codes
`deployment/stats/velocity_sigma.bin`. The historical source also uses the old
`deployment/model` and `deployment/stats` layout. Do not use that smoke target
without correcting these points; the streaming server takes all paths from
its command line.

## What is not claimed

- No clinical, implant, or human real-time claim.
- No closed-loop control claim.
- No remote-network or acquisition-device latency claim.
- No general real-time safety claim from one host run.
