"""Export the verified Phase-3/4 TCN-V1 checkpoint to ONNX deployment artifacts."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from neural_decoder.models import TCNDecoder, count_params
from neural_decoder.utils.io import write_json

WINDOW = 64
KERNEL = 3
DILATIONS = [1, 2, 4, 8]
SIZES = (32, 64, 64, 64)
DROP = 0.10


def export_deployment(
    run34_dir: str | Path,
    phase2_session_dir: str | Path,
    out_dir: str | Path,
    include_stream_arrays: bool = True,
) -> dict:
    """Export PT/ONNX model, stats, golden vectors, and deployment manifest.

    Requires torch, onnx, and onnxruntime. This reconstructs the historical
    export procedure with corrected manifest wording for the input contract.
    """
    import onnx
    import onnxruntime as ort
    import torch

    run34 = Path(run34_dir)
    p2 = Path(phase2_session_dir)
    out = Path(out_dir)
    # Use the same layout as the shipped deployment directory and .gitignore.
    model_out = out / "models" / "tcn_v1.onnx"
    pt_out = out / "models" / "tcn_v1.pt"
    stats_out = out / "normalization"
    gold_out = out / "golden"
    for p in [model_out.parent, stats_out, gold_out]:
        p.mkdir(parents=True, exist_ok=True)

    ckpt_path = run34 / "model.pt"
    metrics_path = run34 / "metrics.json"
    if not ckpt_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Run34 metrics.json and model.pt are required")
    metrics = json.loads(metrics_path.read_text())
    if metrics.get("status") != "complete":
        raise ValueError("Run34 metrics status is not complete")

    neural_mu = np.asarray(np.load(p2 / "neural_mu.npy"), dtype=np.float32)
    neural_sigma = np.asarray(np.load(p2 / "neural_sigma.npy"), dtype=np.float32)
    velocity_mu = np.asarray(np.load(p2 / "velocity_mu.npy"), dtype=np.float32)
    velocity_sigma = np.asarray(np.load(p2 / "velocity_sigma.npy"), dtype=np.float32)
    X_test = np.load(p2 / "X_test.npy", mmap_mode="r")
    C = int(X_test.shape[-1])
    if C != 21:
        raise ValueError(f"Deployment contract expects 21 channels, got {C}")
    if neural_mu.shape != (C,) or neural_sigma.shape != (C,):
        raise ValueError("Neural statistics shape mismatch")
    if not (np.all(neural_sigma > 0) and np.all(velocity_sigma > 0)):
        raise ValueError("Normalization sigma must be positive")

    model = TCNDecoder(C).eval()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    params = count_params(model)
    if params != 76066:
        raise ValueError(f"Expected 76,066 parameters, got {params}")

    x0 = np.asarray(X_test[0:1], dtype=np.float32)
    with torch.inference_mode():
        pt0 = model(torch.from_numpy(x0)).numpy()
    saved_pred = np.asarray(np.load(run34 / "y_pred_normalized.npy"), dtype=np.float32)
    saved_phys = np.asarray(np.load(run34 / "y_pred_physical.npy"), dtype=np.float32)
    err_saved = float(np.max(np.abs(pt0[0] - saved_pred[0])))
    if err_saved >= 1e-5:
        raise ValueError(f"Checkpoint prediction mismatch: {err_saved}")

    torch.onnx.export(
        model,
        (torch.from_numpy(x0),),
        str(model_out),
        input_names=["input"],
        output_names=["velocity"],
        dynamo=True,
        opset_version=18,
        external_data=False,
    )
    onnx_model = onnx.load(str(model_out))
    onnx.checker.check_model(onnx_model)
    sess = ort.InferenceSession(str(model_out), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out_t = sess.get_outputs()[0]
    if list(inp.shape) != [1, WINDOW, C] or list(out_t.shape) != [1, 2]:
        raise ValueError(f"Unexpected ONNX shapes: {inp.shape} -> {out_t.shape}")

    max_ort_err = 0.0
    for i in range(min(8, len(X_test))):
        x = np.asarray(X_test[i : i + 1], dtype=np.float32)
        with torch.inference_mode():
            p = model(torch.from_numpy(x)).numpy()
        q = sess.run(["velocity"], {inp.name: x})[0]
        max_ort_err = max(max_ort_err, float(np.max(np.abs(p - q))))
    if max_ort_err >= 1e-5:
        raise ValueError(f"ONNX Runtime mismatch: {max_ort_err}")

    shutil.copy2(ckpt_path, pt_out)
    for name, arr in {
        "neural_mu": neural_mu,
        "neural_sigma": neural_sigma,
        "velocity_mu": velocity_mu,
        "velocity_sigma": velocity_sigma,
    }.items():
        np.asarray(arr, dtype=np.float32).tofile(stats_out / f"{name}.bin")
    x0[0].astype(np.float32).tofile(gold_out / "input_normalized.bin")
    pt0[0].astype(np.float32).tofile(gold_out / "output_normalized.bin")
    saved_phys[0].astype(np.float32).tofile(gold_out / "output_physical.bin")
    raw0 = np.square(np.maximum(x0[0] * neural_sigma + neural_mu, 0.0)).astype(
        np.float32
    )
    raw0.tofile(gold_out / "input_counts.bin")
    reconstruct = (np.sqrt(np.maximum(raw0, 0.0)) - neural_mu) / neural_sigma
    recon_err = float(np.max(np.abs(reconstruct - x0[0])))
    if recon_err >= 1e-5:
        raise ValueError(f"Raw reconstruction mismatch: {recon_err}")

    if include_stream_arrays:
        X_all = np.asarray(X_test, dtype=np.float32)
        raw_windows = np.square(
            np.maximum(
                X_all * neural_sigma[None, None, :] + neural_mu[None, None, :], 0.0
            )
        ).astype(np.float32)
        np.save(gold_out / "stream_windows_counts.npy", raw_windows)
        np.save(
            gold_out / "stream_true_velocity.npy",
            np.asarray(np.load(run34 / "y_test_physical.npy"), dtype=np.float32),
        )
        np.save(gold_out / "stream_reference_prediction.npy", saved_phys)

    manifest = {
        "dataset": "DANDI 000404",
        "subject": "monk_j",
        "session": "sub-monk-j_ses-session3",
        "model": "TCN-V1",
        "channels": C,
        "window_bins": WINDOW,
        "target_rate_hz": 50,
        "dt_s": 0.02,
        "parameters": params,
        "tcn": {
            "sizes": list(SIZES),
            "kernel": KERNEL,
            "dilations": DILATIONS,
            "dropout": DROP,
            "receptive_field_bins": 61,
            "receptive_field_seconds": 1.22,
        },
        "preprocessing": [
            "historical Phase-2 scaled spike counts (count * native_dt)",
            "sqrt(max(count, 0))",
            "train-only channel normalization (x - mu) / sigma",
        ],
        "postprocessing": ["velocity normalization reversal: pred * sigma + mu"],
        "onnx": {
            "input_name": "input",
            "output_name": "velocity",
            "input_shape": [1, WINDOW, C],
            "output_shape": [1, 2],
            "opset": 18,
        },
        "verification": {
            "saved_prediction_max_abs_error": err_saved,
            "onnxruntime_max_abs_error": max_ort_err,
            "raw_reconstruction_max_abs_error": recon_err,
        },
        "input_contract_note": (
            "The server expects scaled counts in the stored golden range "
            "(about 0 to 0.01), not raw integer spike counts."
        ),
    }
    write_json(manifest, out / "deployment_manifest.json")
    return manifest
