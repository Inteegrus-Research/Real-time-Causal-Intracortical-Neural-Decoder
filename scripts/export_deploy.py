#!/usr/bin/env python3
"""Export the verified TCN-V1 checkpoint to ONNX, stats, and golden vectors."""
from __future__ import annotations

import argparse
from pathlib import Path

from neural_decoder.deployment.export import export_deployment


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run34-dir", type=Path, required=True)
    ap.add_argument("--phase2-session-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("deployment"))
    ap.add_argument(
        "--skip-stream-arrays",
        action="store_true",
        help="Do not write the large Phase-8 streaming golden arrays.",
    )
    args = ap.parse_args()
    manifest = export_deployment(
        args.run34_dir,
        args.phase2_session_dir,
        args.output_dir,
        include_stream_arrays=not args.skip_stream_arrays,
    )
    print(f"Exported deployment artifacts -> {args.output_dir}")
    print(f"Parameters: {manifest['parameters']}")


if __name__ == "__main__":
    main()
