#!/usr/bin/env python3
"""Run the Phase-2 DANDI 000404 preprocessing pipeline."""
from __future__ import annotations

import argparse
from pathlib import Path

from neural_decoder.config import load_config, resolve_path
from neural_decoder.preprocessing.pipeline import run_phase2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--raw-root", type=Path, default=None)
    ap.add_argument("--artifact-root", type=Path, default=None)
    ap.add_argument("--report-root", type=Path, default=None)
    ap.add_argument("--dandiset-id", default=None)
    ap.add_argument(
        "--correct-count-scaling",
        action="store_true",
        help="Use reconstructed true spike-count scaling instead of historical scaling.",
    )
    args = ap.parse_args()
    cfg = load_config(args.config)
    ds = cfg["dataset"]
    p2 = dict(cfg["phase2"])
    if args.correct_count_scaling:
        p2["legacy_count_scaling"] = False
    raw_root = args.raw_root or resolve_path(ds["raw_root"])
    artifact_root = args.artifact_root or resolve_path(ds["artifact_root"])
    report_root = args.report_root or resolve_path(ds["report_root"])
    summaries = run_phase2(
        raw_root=raw_root,
        artifact_root=artifact_root,
        report_root=report_root,
        phase2_config=p2,
        dandiset_id=args.dandiset_id or ds["dandiset_id"],
    )
    print(f"Processed {len(summaries)} sessions -> {artifact_root}")


if __name__ == "__main__":
    main()
