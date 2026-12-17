"""Tree-based baselines operating on flattened sensor windows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from ..config import resolve_path
from .base import RULModel


def flatten_windows(windows: np.ndarray) -> np.ndarray:
    """Flatten ``(n, timesteps, features)`` windows into tabular rows."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows, got shape {windows.shape}")
    return windows.reshape(windows.shape[0], -1).astype("float32")


def build_sklearn_estimator(name: str, params: dict[str, Any]):
    """Construct a Random Forest or XGBoost regressor from configuration."""
    key = name.lower()
    if key in {"rf", "random_forest", "randomforest"}:
        allowed = {"n_estimators", "min_samples_leaf", "max_features", "n_jobs", "random_state"}
        return RandomForestRegressor(**{k: v for k, v in params.items() if k in allowed})
    if key in {"xgb", "xgboost"}:
        allowed = {
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "objective",
            "tree_method",
            "n_jobs",
            "random_state",
            "early_stopping_rounds",
        }
        return XGBRegressor(**{k: v for k, v in params.items() if k in allowed})
    raise ValueError(f"Unknown sklearn model: {name}")


class FlattenedSklearnModel(RULModel):
    """Wrap a scikit-learn-compatible regressor for 3D window inputs."""

    def __init__(self, estimator: Any, *, name: str):
        self.estimator = estimator
        self.name = name
        self.history: dict[str, Any] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict:
        X_flat = flatten_windows(X_train)
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            # Only gradient-boosted trees expose early_stopping_rounds. Random Forest
            # has no such attribute and must not receive eval_set.
            if getattr(self.estimator, "early_stopping_rounds", None):
                fit_kwargs["eval_set"] = [(flatten_windows(X_val), np.asarray(y_val))]
                fit_kwargs["verbose"] = False
        self.estimator.fit(X_flat, np.asarray(y_train), **fit_kwargs)
        best_iteration = getattr(self.estimator, "best_iteration", None)
        self.history = {
            "n_training_samples": int(len(X_train)),
            "n_flattened_features": int(X_flat.shape[1]),
            "best_iteration": int(best_iteration) if best_iteration is not None else None,
        }
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.estimator.predict(flatten_windows(X)), dtype="float32")

    def save(self, path: str | Path) -> Path:
        resolved = resolve_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"name": self.name, "estimator": self.estimator, "history": self.history}, resolved)
        return resolved

    @classmethod
    def load(cls, path: str | Path) -> "FlattenedSklearnModel":
        resolved = resolve_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Model artifact not found: {resolved}")
        payload = joblib.load(resolved)
        return cls(payload["estimator"], name=payload.get("name", "sklearn"))
