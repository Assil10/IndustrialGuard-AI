"""Small, dependency-light persistence helpers for artifacts and reports."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..config import resolve_path


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_json(payload: Any, path: str | Path) -> Path:
    """Write JSON atomically so interrupted runs cannot corrupt artifacts."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{resolved.name}.", suffix=".tmp", dir=str(resolved.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
            handle.write("\n")
        os.replace(tmp_name, resolved)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    return resolved


def write_json(payload: Any, path: str | Path) -> Path:
    """Alias for :func:`atomic_write_json`."""
    return atomic_write_json(payload, path)


def read_json(path: str | Path) -> Any:
    """Read a JSON artifact."""
    resolved = resolve_path(path)
    with resolved.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_json_if_exists(path: str | Path, default: Any | None = None) -> Any:
    """Read JSON when present, otherwise return ``default``."""
    resolved = resolve_path(path)
    if not resolved.exists():
        return default
    return read_json(resolved)


def append_jsonl(record: dict[str, Any], path: str | Path) -> Path:
    """Append a single JSON line to an event log."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return resolved


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read all JSON-line records from an event log."""
    resolved = resolve_path(path)
    if not resolved.exists():
        return []
    records: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_dataframe(frame: pd.DataFrame, path: str | Path, *, index: bool = False) -> Path:
    """Write a DataFrame as parquet when pyarrow is available, else CSV."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if resolved.suffix.lower() == ".parquet":
        try:
            frame.to_parquet(resolved, index=index)
            return resolved
        except (ImportError, ValueError):
            resolved = resolved.with_suffix(".csv")
    frame.to_csv(resolved, index=index)
    return resolved


def read_dataframe(path: str | Path) -> pd.DataFrame:
    """Read a CSV or parquet artifact produced by :func:`write_dataframe`."""
    resolved = resolve_path(path)
    if not resolved.exists():
        alternative = resolved.with_suffix(".csv" if resolved.suffix == ".parquet" else ".parquet")
        if alternative.exists():
            resolved = alternative
        else:
            raise FileNotFoundError(f"Artifact not found: {resolved}")
    if resolved.suffix.lower() == ".parquet":
        return pd.read_parquet(resolved)
    return pd.read_csv(resolved)


def slugify(values: Iterable[str]) -> str:
    """Return a lowercase underscore-safe slug."""
    return "_".join(str(value).strip().lower().replace(" ", "_") for value in values)
