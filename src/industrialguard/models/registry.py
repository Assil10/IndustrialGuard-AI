"""Loading trained models from local artifacts."""

from __future__ import annotations

from industrialguard.config import resolve_path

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


def load_model(subset: str, name: str):
    """Load a locally trained model by subset and name."""
    subset = subset.upper()
    key = canonical_name(name)
    if key in {"lstm", "gru"}:
        path = resolve_path("models") / f"{subset}_{key}.pt"
        return TorchSequenceModel.load(path)
    path = resolve_path("models") / f"{subset}_{key}.joblib"
    return FlattenedSklearnModel.load(path)
