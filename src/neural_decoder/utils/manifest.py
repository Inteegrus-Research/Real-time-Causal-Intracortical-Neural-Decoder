"""Artifact manifest creation and verification."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_decoder.utils.io import sha256_file


def build_manifest(
    root: str | Path,
    entries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a manifest from explicit entries or by walking *root*.

    Explicit entries may contain relative ``path``, ``artifact_type``,
    ``phase``, ``provenance_category``, ``source_path``, ``required``, and
    ``redistribution_status``. Size and SHA-256 are computed locally.
    """
    base = Path(root).resolve()
    if entries is None:
        entries = [
            {"path": str(p.relative_to(base))}
            for p in sorted(base.rglob("*"))
            if p.is_file()
        ]
    rows = []
    for entry in entries:
        rel = entry["path"]
        p = base / rel
        if not p.is_file():
            raise FileNotFoundError(p)
        rows.append(
            {
                "path": rel,
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
                "artifact_type": entry.get("artifact_type", "file"),
                "phase": entry.get("phase", "unknown"),
                "experiment_id": entry.get("experiment_id"),
                "provenance_category": entry.get("provenance_category", "historical_artifact"),
                "source_path": entry.get("source_path"),
                "required_for_analysis_or_deployment": bool(entry.get("required", False)),
                "redistribution_status": entry.get("redistribution_status", "unresolved"),
            }
        )
    return {"schema_version": 1, "root": ".", "files": rows}


def verify_manifest(manifest_path: str | Path, root: str | Path) -> list[str]:
    """Return a list of mismatches; an empty list means all files match."""
    manifest = json.loads(Path(manifest_path).read_text())
    base = Path(root).resolve()
    errors: list[str] = []
    for row in manifest.get("files", []):
        p = base / row["path"]
        if not p.is_file():
            errors.append(f"missing: {row['path']}")
            continue
        if p.stat().st_size != row["size_bytes"]:
            errors.append(f"size mismatch: {row['path']}")
        if sha256_file(p) != row["sha256"]:
            errors.append(f"sha256 mismatch: {row['path']}")
    return errors
