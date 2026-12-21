#!/usr/bin/env python3
"""Build a machine-readable manifest for repository artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_decoder.utils.manifest import build_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--entries", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=Path("results/manifests/artifacts.json"))
    args = ap.parse_args()
    entries = json.loads(args.entries.read_text()) if args.entries else None
    manifest = build_manifest(args.root, entries)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest['files'])} entries -> {args.output}")


if __name__ == "__main__":
    main()
