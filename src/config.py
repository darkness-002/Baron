"""Centralized YAML configuration loader and path/device utilities."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load configuration dictionary from a YAML file.

    Args:
        config_path: Optional path to a YAML config file. Defaults to
            ``configs/config.yaml`` relative to the repository root.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return data


def get_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load config and optionally apply shallow/nested overrides."""
    cfg = load_config(config_path)
    if overrides:
        cfg = _deep_merge(cfg, overrides)
    return cfg


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in updates.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def resolve_path(path_value: str | Path, ensure_parent: bool = False) -> Path:
    """Resolve a path relative to the repository root."""
    path = Path(path_value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if ensure_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    return path


def resolve_device(device_pref: str = "auto") -> str:
    """Resolve PyTorch execution device ('cpu' or 'cuda')."""
    if device_pref and device_pref != "auto":
        return device_pref
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
