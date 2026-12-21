#!/usr/bin/env python3
"""Verify repository artifacts against the stored manifest."""
from __future__ import annotations

import argparse
from pathlib import Path

from neural_decoder.utils.manifest import verify_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        type=Path,
        default=Path("results/manifests/artifacts.json"),
    )
    ap.add_argument("--root", type=Path, default=Path("."))
    args = ap.parse_args()
    errors = verify_manifest(args.manifest, args.root)
    if errors:
        print("Artifact verification FAILED")
        for error in errors:
            print(" -", error)
        raise SystemExit(1)
    print("Artifact verification PASSED")


if __name__ == "__main__":
    main()
