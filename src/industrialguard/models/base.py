"""Minimal common interface for RUL regressors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class RULModel(ABC):
    """Interface shared by tree-based and neural RUL models."""

    name: str

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict:
        """Fit the model and return an optional training-history dictionary."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return RUL predictions for a window array."""

    @abstractmethod
    def save(self, path: str | Path) -> Path:
        """Persist model artifacts locally."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "RULModel":
        """Load a previously saved model."""
