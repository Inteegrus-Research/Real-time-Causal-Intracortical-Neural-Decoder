#!/usr/bin/env python3
"""Run the Phase-5 TCN-V1 context and channel-reduction ablations."""
from __future__ import annotations

import argparse
from pathlib import Path

from neural_decoder.analysis.phase5 import run_phase5
from neural_decoder.config import load_config, resolve_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--phase2-root", type=Path, default=None)
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    phase2_root = args.phase2_root or resolve_path(cfg["dataset"]["artifact_root"])
    output_root = args.output_root or resolve_path("results/phase5_rerun")
    summary = run_phase5(
        artifact_root=phase2_root,
        output_root=output_root,
        cfg=cfg["phase5"],
        device=args.device,
    )
    print(summary)


if __name__ == "__main__":
    main()
