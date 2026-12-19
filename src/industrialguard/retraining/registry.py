"""Local model registry for champion versions and rollback metadata."""

from __future__ import annotations

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..config import resolve_path
from ..utils.io import read_json, utc_now, write_json

_VERSION_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")
REQUIRED_MANIFEST_KEYS = {
    "version",
    "subset",
    "model_name",
    "model_path",
    "calibration_path",
    "feature_columns",
    "sequence_length",
    "n_features",
}


def _next_version(version: str) -> str:
    match = _VERSION_RE.match(str(version))
    if not match:
        raise ValueError(f"Unsupported version format: {version}")
    major, minor, patch = (int(value) for value in match.groups())
    return f"v{major}.{minor + 1}.{patch}"


def version_dir(subset: str, version: str, root: str | Path = "artifacts/registry/versions") -> Path:
    return resolve_path(root) / subset.upper() / str(version)


def manifest_path(subset: str, version: str, root: str | Path = "artifacts/registry/versions") -> Path:
    return version_dir(subset, version, root) / "manifest.json"


def validate_manifest(manifest: dict[str, Any], *, subset: str | None = None) -> dict[str, Any]:
    missing = sorted(REQUIRED_MANIFEST_KEYS - set(manifest))
    if missing:
        raise ValueError(f"Manifest missing required keys: {missing}")
    if subset and str(manifest.get("subset", "")).upper() != subset.upper():
        raise ValueError(f"Manifest subset {manifest.get('subset')} does not match {subset}")
    model_path = resolve_path(manifest["model_path"])
    calibration_path = resolve_path(manifest["calibration_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Manifest model artifact missing: {model_path}")
    if not calibration_path.exists():
        raise FileNotFoundError(f"Manifest calibration artifact missing: {calibration_path}")
    calibration = read_json(calibration_path)
    if "calibration" not in calibration:
        raise ValueError("Calibration artifact missing 'calibration' payload")
    cal_model_version = calibration.get("model_version")
    if cal_model_version and str(cal_model_version) != str(manifest["version"]):
        raise ValueError(
            f"Calibration model_version {cal_model_version} does not match manifest version {manifest['version']}"
        )
    cal_model = calibration.get("model")
    if cal_model and str(cal_model) != str(manifest["model_name"]):
        raise ValueError(
            f"Calibration model {cal_model} does not match manifest model_name {manifest['model_name']}"
        )
    return manifest


def load_manifest(path: str | Path, *, subset: str | None = None) -> dict[str, Any]:
    manifest = read_json(path)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    return validate_manifest(manifest, subset=subset)


@contextmanager
def _registry_lock(path: Path):
    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            handle.write("lock")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class ModelRegistry:
    """JSON-backed registry for versioned champion manifests.

    The registry points to an immutable version manifest. The manifest binds the
    model binary and its conformal calibration artifact to the same version.
    """

    def __init__(self, path: str | Path = "artifacts/registry/models.json"):
        self.path = resolve_path(path)

    def load(self) -> dict:
        if not self.path.exists():
            return {"schema_version": 2, "models": {}}
        payload = read_json(self.path)
        payload.setdefault("schema_version", 2)
        payload.setdefault("models", {})
        return payload

    def save(self, payload: dict) -> Path:
        return write_json(payload, self.path)

    def champion(self, subset: str) -> dict | None:
        payload = self.load()
        return payload.get("models", {}).get(subset.upper(), {}).get("champion")

    def initialize(self, subset: str, entry: dict) -> dict:
        """Create or preserve a champion entry."""
        with _registry_lock(self.path):
            payload = self.load()
            subset = subset.upper()
            models = payload.setdefault("models", {})
            if subset in models and models[subset].get("champion"):
                return payload
            champion = {**entry, "registered_at": entry.get("registered_at") or utc_now()}
            models[subset] = {"champion": champion, "promotions": [champion], "failed_candidates": []}
            self.save(payload)
            return payload

    def promote(self, subset: str, entry: dict) -> dict:
        """Promote an entry as the new champion and record the previous version."""
        with _registry_lock(self.path):
            payload = self.load()
            subset = subset.upper()
            record = payload.setdefault("models", {}).setdefault(
                subset, {"champion": None, "promotions": [], "failed_candidates": []}
            )
            previous = record.get("champion")
            version = _next_version(previous["version"]) if previous and previous.get("version") else entry.get("version", "v1.1.0")
            promoted = {
                **entry,
                "version": version,
                "promoted_at": utc_now(),
                "previous_version": previous.get("version") if previous else None,
            }
            # Validate manifest before mutating active pointer.
            manifest = promoted.get("manifest_path")
            if manifest:
                load_manifest(resolve_path(manifest), subset=subset)
            record["champion"] = promoted
            promotions = record.setdefault("promotions", [])
            promotions.append(promoted)
            self.save(payload)
            return promoted

    def record_failure(self, subset: str, event: dict) -> None:
        """Append a non-promotion event without changing the champion."""
        with _registry_lock(self.path):
            payload = self.load()
            subset = subset.upper()
            record = payload.setdefault("models", {}).setdefault(
                subset, {"champion": None, "promotions": [], "failed_candidates": []}
            )
            failures = record.setdefault("failed_candidates", [])
            failures.append({"recorded_at": utc_now(), **event})
            self.save(payload)


def rollback_to_previous(registry: ModelRegistry, subset: str) -> dict | None:
    """Restore the previous champion from the promotion log.

    Returns the restored champion entry, or ``None`` when no earlier version exists.
    The restored version's manifest must still exist and validate.
    """
    with _registry_lock(registry.path):
        payload = registry.load()
        record = payload.get("models", {}).get(subset.upper(), {})
        promotions = list(record.get("promotions", []))
        current = record.get("champion")
        if len(promotions) < 2:
            return None
        previous = promotions[-2]
        manifest = previous.get("manifest_path")
        if manifest:
            load_manifest(resolve_path(manifest), subset=subset)
        restored = {**previous, "restored_at": utc_now()}
        record["champion"] = restored
        record["promotions"] = promotions[:-1]
        record.setdefault("rollbacks", []).append(
            {"rolled_back_at": utc_now(), "from_version": current.get("version") if current else None, "to_version": restored.get("version")}
        )
        registry.save(payload)
        return restored

