"""Deployment helpers.

The export routine is imported lazily so the contract helpers work without
PyTorch or ONNX installed.
"""
from neural_decoder.deployment.contract import (
    denormalize_velocity,
    load_stats,
    normalize_scaled_counts,
    reconstruct_scaled_counts,
    verify_golden,
)


def export_deployment(*args, **kwargs):
    from neural_decoder.deployment.export import export_deployment as _export

    return _export(*args, **kwargs)


__all__ = [
    "denormalize_velocity",
    "load_stats",
    "normalize_scaled_counts",
    "reconstruct_scaled_counts",
    "verify_golden",
    "export_deployment",
]
