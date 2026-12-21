#!/usr/bin/env python3
"""Run the Phase-3/4 9-model benchmark on frozen Phase-2 artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path

from neural_decoder.config import load_config, resolve_path
from neural_decoder.datasets.phase2 import discover_sessions
from neural_decoder.training.benchmark import run_benchmark


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--phase2-root", type=Path, default=None)
    ap.add_argument("--output-root", type=Path, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    phase2_root = args.phase2_root or resolve_path(cfg["dataset"]["artifact_root"])
    output_root = args.output_root or resolve_path("results/phase3_4_rerun")
    sessions = discover_sessions(phase2_root)
    if args.sessions:
        wanted = set(args.sessions)
        sessions = [
            s
            for s in sessions
            if s["session"] in wanted or f"{s['subject']}/{s['session']}" in wanted
        ]
    if not sessions:
        raise SystemExit(f"No Phase-2 sessions found under {phase2_root}")
    results = run_benchmark(
        sessions,
        output_root,
        cfg=cfg["phase3_4"],
        models=args.models,
        device=args.device,
        resume=not args.no_resume,
    )
    print(f"Completed {len(results)} runs -> {output_root}")


if __name__ == "__main__":
    main()
