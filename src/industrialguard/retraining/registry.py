"""Local model registry for champion versions and rollback metadata."""

from __future__ import annotations

import re
from pathlib import Path

from ..config import resolve_path
from ..utils.io import read_json, utc_now, write_json

_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def _next_version(version: str) -> str:
    match = _VERSION_RE.match(str(version))
    if not match:
        raise ValueError(f"Unsupported version format: {version}")
    major, minor, patch = (int(value) for value in match.groups())
    return f"v{major}.{minor + 1}.{patch}"


class ModelRegistry:
    """JSON-backed registry. Model binaries stay in the gitignored ``models/`` dir."""

    def __init__(self, path: str | Path = "artifacts/registry/models.json"):
        self.path = resolve_path(path)

    def load(self) -> dict:
        if not self.path.exists():
            return {"schema_version": 1, "models": {}}
        return read_json(self.path)

    def save(self, payload: dict) -> Path:
        return write_json(payload, self.path)

    def champion(self, subset: str) -> dict | None:
        payload = self.load()
        return payload.get("models", {}).get(subset.upper(), {}).get("champion")

    def initialize(self, subset: str, entry: dict) -> dict:
        """Create or preserve a champion entry."""
        payload = self.load()
        subset = subset.upper()
        models = payload.setdefault("models", {})
        if subset in models and models[subset].get("champion"):
            return payload
        models[subset] = {
            "champion": {**entry, "registered_at": entry.get("registered_at") or utc_now()},
            "promotions": [],
        }
        self.save(payload)
        return payload

    def promote(self, subset: str, entry: dict) -> dict:
        """Promote an entry as the new champion and record the previous version."""
        payload = self.load()
        subset = subset.upper()
        record = payload.setdefault("models", {}).setdefault(subset, {"champion": None, "promotions": []})
        previous = record.get("champion")
        version = _next_version(previous["version"]) if previous else entry.get("version", "v1.1.0")
        promoted = {
            **entry,
            "version": version,
            "promoted_at": utc_now(),
            "previous_version": previous.get("version") if previous else None,
        }
        record["champion"] = promoted
        promotions = record.setdefault("promotions", [])
        promotions.append(promoted)
        self.save(payload)
        return promoted

    def record_failure(self, subset: str, event: dict) -> None:
        """Append a non-promotion event without changing the champion."""
        payload = self.load()
        subset = subset.upper()
        record = payload.setdefault("models", {}).setdefault(subset, {"champion": None, "promotions": []})
        failures = record.setdefault("failed_candidates", [])
        failures.append({"recorded_at": utc_now(), **event})
        self.save(payload)


def rollback_to_previous(registry: ModelRegistry, subset: str) -> dict | None:
    """Restore the previous champion from the promotion log.

    Returns the restored champion entry, or ``None`` when no earlier version exists.
    """
    payload = registry.load()
    record = payload.get("models", {}).get(subset.upper(), {})
    promotions = list(record.get("promotions", []))
    current = record.get("champion")
    if len(promotions) < 2:
        return None
    previous = promotions[-2]
    record["champion"] = {**previous, "restored_at": utc_now()}
    record["promotions"] = promotions[:-1]
    record.setdefault("rollbacks", []).append(
        {"rolled_back_at": utc_now(), "from_version": current.get("version") if current else None}
    )
    registry.save(payload)
    return record["champion"]
