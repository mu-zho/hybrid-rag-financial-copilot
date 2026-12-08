"""Configuration loading and atomic JSON persistence utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load YAML project configuration."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a UTF-8 JSON file into a Python dictionary."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json_atomic(data: dict[str, Any], path: Path) -> None:
    """Atomically write a dictionary as formatted UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)
