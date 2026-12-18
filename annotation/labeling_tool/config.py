"""YAML config loader for the Ego-CES labeling tool."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PyYAML is required for --config; install it (pip install pyyaml)."
        ) from exc

    if not path.exists():
        raise SystemExit(f"Config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise SystemExit(f"Failed to parse config {path}: {exc}")
    if not isinstance(data, dict):
        raise SystemExit(f"Config {path} must be a YAML mapping at the top level")

    roots = data.get("dataset_roots") or {}
    if not isinstance(roots, dict):
        raise SystemExit("config 'dataset_roots' must be a mapping of name: path")
    data["dataset_roots"] = {str(k).strip().lower(): str(v) for k, v in roots.items()}
    return data
