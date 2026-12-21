"""Discovery and validation of frozen Phase-2 session artifacts."""
from __future__ import annotations

from pathlib import Path

REQUIRED_ARTIFACTS = [
    "X_train.npy",
    "X_val.npy",
    "X_test.npy",
    "Y_train.npy",
    "Y_val.npy",
    "Y_test.npy",
    "neural_mu.npy",
    "neural_sigma.npy",
    "velocity_mu.npy",
    "velocity_sigma.npy",
    "metadata_train.csv",
    "metadata_val.csv",
    "metadata_test.csv",
]


def artifact_set_complete(directory: str | Path) -> bool:
    """Return True when a session directory has all required files."""
    d = Path(directory)
    return d.is_dir() and all((d / name).is_file() for name in REQUIRED_ARTIFACTS)


def find_phase2_root(candidates: list[str | Path] | None = None) -> Path:
    """Find the ``artifacts`` root that contains session directories."""
    search = [Path(c).expanduser() for c in (candidates or [])]
    for candidate in search:
        if candidate.name == "artifacts" and candidate.is_dir():
            if any(artifact_set_complete(p.parent) for p in candidate.rglob("X_train.npy")):
                return candidate
        artifacts = candidate / "artifacts"
        if artifacts.is_dir():
            if any(artifact_set_complete(p.parent) for p in artifacts.rglob("X_train.npy")):
                return artifacts
        if candidate.is_dir() and any(
            artifact_set_complete(p.parent) for p in candidate.rglob("X_train.npy")
        ):
            return candidate if candidate.name == "artifacts" else candidate
    raise FileNotFoundError(
        "Phase-2 artifact root not found. Pass --phase2-root or set the config."
    )


def discover_sessions(artifact_root: str | Path) -> list[dict]:
    """Discover deterministic session records under an artifacts root."""
    root = Path(artifact_root)
    found = []
    for x in root.rglob("X_train.npy"):
        d = x.parent
        if not artifact_set_complete(d):
            continue
        rel = d.relative_to(root).parts
        subject = rel[-2] if len(rel) >= 2 else "unknown_subject"
        session = rel[-1] if len(rel) >= 1 else d.name
        found.append({"subject": str(subject), "session": str(session), "path": d})
    unique = {str(r["path"]): r for r in found}
    return sorted(unique.values(), key=lambda r: (r["subject"], r["session"]))
