"""Loading trained models from local artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from industrialguard.config import resolve_path
from industrialguard.utils.io import read_json

from .sklearn_models import FlattenedSklearnModel
from .torch_models import TorchSequenceModel

CANONICAL = {
    "rf": "random_forest",
    "random_forest": "random_forest",
    "xgb": "xgboost",
    "xgboost": "xgboost",
    "lstm": "lstm",
    "gru": "gru",
}


def canonical_name(name: str) -> str:
    """Normalize model aliases to canonical artifact names."""
    key = name.lower()
    if key not in CANONICAL:
        raise ValueError(f"Unknown model name: {name}")
    return CANONICAL[key]


def _suffix(name: str) -> str:
    return "pt" if canonical_name(name) in {"lstm", "gru"} else "joblib"


def load_model_from_path(path: str | Path, *, model_name: str | None = None):
    """Load a model from an explicit artifact path."""
    resolved = resolve_path(path)
    name = canonical_name(model_name) if model_name else None
    if name is None:
        suffix = resolved.suffix.lower()
        name = "lstm" if suffix == ".pt" else "xgboost"
    if name in {"lstm", "gru"}:
        return TorchSequenceModel.load(resolved)
    return FlattenedSklearnModel.load(resolved)


def load_model(subset: str, name: str):
    """Load a locally trained model by subset and name.

    Prefers the active champion manifest when it matches the requested model.
    Falls back to legacy `models/{subset}_{name}.{ext}` path for compatibility.
    """
    subset = subset.upper()
    key = canonical_name(name)
    # Prefer versioned champion manifest when it matches.
    try:
        from ..retraining.registry import ModelRegistry, load_manifest as load_version_manifest
        champ = ModelRegistry(resolve_path("artifacts/registry/models.json")).champion(subset)
        if champ and canonical_name(str(champ.get("model", ""))) == key and champ.get("manifest_path"):
            manifest = load_version_manifest(resolve_path(champ["manifest_path"]), subset=subset)
            return load_manifest_model(manifest)
    except Exception:
        pass
    path = resolve_path("models") / f"{subset}_{key}.{_suffix(key)}"
    return load_model_from_path(path, model_name=key)


def load_manifest_model(manifest: dict[str, Any]):
    """Load the model binary referenced by a validated version manifest."""
    return load_model_from_path(manifest["model_path"], model_name=str(manifest["model_name"]))


def load_manifest(path: str | Path, *, subset: str | None = None) -> dict[str, Any]:
    """Load and minimally validate a model version manifest."""
    resolved = resolve_path(path)
    manifest = read_json(resolved)
    if not isinstance(manifest, dict):
        raise ValueError(f"Manifest must be a JSON object: {resolved}")
    required = {"version", "subset", "model_name", "model_path", "calibration_path", "feature_columns", "sequence_length", "n_features"}
    missing = sorted(required - set(manifest))
    if missing:
        raise ValueError(f"Manifest missing keys {missing}: {resolved}")
    if subset and str(manifest["subset"]).upper() != subset.upper():
        raise ValueError(f"Manifest subset mismatch: {manifest.get('subset')} != {subset}")
    return manifest
