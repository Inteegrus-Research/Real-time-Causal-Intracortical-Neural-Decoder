"""Configuration loading with portable path resolution."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "project_defaults.json"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the project JSON configuration.

    Missing keys are taken from the packaged defaults. User values override
    defaults at the top level of each section.
    """
    defaults = json.loads(DEFAULT_CONFIG_PATH.read_text())
    if path is None:
        return defaults
    user = json.loads(Path(path).read_text())
    merged = deepcopy(defaults)
    for section, values in user.items():
        if isinstance(values, dict) and isinstance(merged.get(section), dict):
            merged[section].update(values)
        else:
            merged[section] = values
    return merged


def resolve_path(path: str | Path, base: str | Path | None = None) -> Path:
    """Resolve a path relative to *base* (default: current directory)."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (Path(base) if base is not None else Path.cwd()) / p
