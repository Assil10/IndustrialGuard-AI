"""Centralized YAML configuration loading and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """A small dict wrapper with dotted-path access and project-relative paths."""

    def get_nested(self, dotted_key: str, default: Any | None = None) -> Any:
        """Return a value addressed by a dotted key such as ``models.lstm.hidden_size``."""
        node: Any = self
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_key: str) -> Any:
        """Return a nested value or raise ``KeyError`` when it is missing."""
        sentinel = object()
        value = self.get_nested(dotted_key, sentinel)
        if value is sentinel:
            raise KeyError(f"Missing required configuration key: {dotted_key}")
        return value

    def path(self, dotted_key: str, *, create: bool = False) -> Path:
        """Resolve a configured path relative to the project root."""
        raw = str(self.require(dotted_key))
        path = Path(raw)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        if create:
            path.mkdir(parents=True, exist_ok=True)
        return path


def resolve_path(path: str | Path, *, create: bool = False) -> Path:
    """Resolve ``path`` against the project root when it is relative."""
    result = Path(path)
    if not result.is_absolute():
        result = PROJECT_ROOT / result
    if create:
        result.mkdir(parents=True, exist_ok=True)
    return result


def load_yaml(path: str | Path) -> Config:
    """Load a YAML file into a :class:`Config` instance."""
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")
    with resolved.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration root must be a mapping: {resolved}")
    return Config(payload)


def load_config(name: str) -> Config:
    """Load a named configuration from the ``configs`` directory."""
    filename = name if name.endswith((".yaml", ".yml")) else f"{name}.yaml"
    return load_yaml(Path("configs") / filename)


def ensure_runtime_dirs(config: Config | None = None) -> None:
    """Create the standard local-only runtime directories."""
    directories = [
        "data/raw",
        "data/processed",
        "artifacts/runtime",
        "artifacts/experiments",
        "artifacts/registry",
        "models/checkpoints",
        "reports/figures",
        "logs",
    ]
    for directory in directories:
        resolve_path(directory, create=True)
    if config is not None:
        for dotted in ("paths.raw_dir", "paths.processed_dir", "paths.artifacts_dir"):
            value = config.get_nested(dotted)
            if value:
                resolve_path(str(value), create=True)


def env_bool(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}
