"""Sensor filtering and feature scaling fitted on training engines only."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from ..config import resolve_path


def get_scaler(name: str = "standard"):
    """Return a fresh scikit-learn scaler instance by name."""
    scalers = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }
    key = str(name).lower()
    if key not in scalers:
        raise ValueError(f"Unknown scaler '{name}'. Choose from {sorted(scalers)}")
    return scalers[key]()


def drop_uninformative_sensors(
    train_frame: pd.DataFrame,
    *,
    configured_drops: Sequence[str] = (),
    threshold: float = 1.0e-8,
) -> list[str]:
    """Identify constant/uninformative sensors using training data only.

    Returns a sorted list of sensor names to drop. The same list is later applied to
    calibration, validation, and test data to prevent leakage.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    drops = {str(value) for value in configured_drops}
    for column in train_frame.columns:
        if not column.startswith("s") or not column[1:].isdigit():
            continue
        if float(train_frame[column].std(ddof=0)) < threshold:
            drops.add(column)
    return sorted(drops)


def fit_scaler(
    train_frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    name: str = "standard",
):
    """Fit a scaler on training-engine rows and return it."""
    columns = list(feature_columns)
    if not columns:
        raise ValueError("feature_columns must not be empty")
    scaler = get_scaler(name)
    scaler.fit(train_frame[columns].to_numpy(dtype="float64"))
    return scaler


def transform_frame(
    frame: pd.DataFrame,
    scaler,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Return a copy of ``frame`` with scaled feature columns."""
    result = frame.copy()
    columns = list(feature_columns)
    values = scaler.transform(result[columns].to_numpy(dtype="float64"))
    result[columns] = values.astype("float32")
    return result


def apply_scaler_to_windows(windows: np.ndarray, scaler) -> np.ndarray:
    """Apply a row-fitted scaler to a 3D window array without refitting."""
    if windows.ndim != 3:
        raise ValueError(f"Expected 3D windows, got shape {windows.shape}")
    n_samples, n_steps, n_features = windows.shape
    flat = windows.reshape(-1, n_features).astype("float64")
    scaled = scaler.transform(flat)
    return scaled.astype("float32").reshape(n_samples, n_steps, n_features)


def save_scaler(scaler, path: str | Path) -> Path:
    """Persist a fitted scaler locally (artifact is gitignored)."""
    resolved = resolve_path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, resolved)
    return resolved


def load_scaler(path: str | Path):
    """Load a fitted scaler."""
    resolved = resolve_path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Scaler artifact not found: {resolved}")
    return joblib.load(resolved)
