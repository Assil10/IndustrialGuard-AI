"""RUL evaluation metrics, including the asymmetric NASA scoring function."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def nasa_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Compute the C-MAPSS asymmetric score (lower is better).

    With ``d = pred - true``:

    - ``d > 0`` (over-predicting RUL, i.e. delaying maintenance) uses ``exp(d / 10) - 1``
    - ``d <= 0`` (under-predicting RUL, i.e. early maintenance) uses ``exp(-d / 13) - 1``

    The smaller divisor for positive errors makes over-prediction costlier for the same
    absolute error. Predictions are clipped at zero because negative RUL is unphysical.
    """
    true = np.asarray(y_true, dtype="float64")
    pred = np.clip(np.asarray(y_pred, dtype="float64"), a_min=0.0, a_max=None)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true={true.shape}, pred={pred.shape}")
    delta = pred - true
    late = delta < 0
    score = np.where(late, np.exp(-delta / 13.0) - 1.0, np.exp(delta / 10.0) - 1.0)
    return float(score.mean())


def regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Return MAE, RMSE, NASA score, bias and R²."""
    true = np.asarray(y_true, dtype="float64")
    pred = np.clip(np.asarray(y_pred, dtype="float64"), a_min=0.0, a_max=None)
    if true.shape != pred.shape:
        raise ValueError(f"Shape mismatch: true={true.shape}, pred={pred.shape}")
    error = pred - true
    return {
        "mae": float(mean_absolute_error(true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(true, pred))),
        "nasa_score": nasa_score(true, pred),
        "bias": float(error.mean()),
        "r2": float(r2_score(true, pred)) if len(true) > 1 else float("nan"),
        "n": int(len(true)),
    }


def per_engine_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    engine_ids: Sequence[int],
) -> pd.DataFrame:
    """Compute MAE/RMSE/NASA score for each engine."""
    frame = pd.DataFrame(
        {
            "engine_id": np.asarray(engine_ids),
            "y_true": np.asarray(y_true, dtype="float64"),
            "y_pred": np.clip(np.asarray(y_pred, dtype="float64"), 0.0, None),
        }
    )
    rows = []
    for engine_id, group in frame.groupby("engine_id", sort=True):
        metrics = regression_metrics(group["y_true"], group["y_pred"])
        rows.append({"engine_id": int(engine_id), **metrics})
    return pd.DataFrame(rows)


def residual_summary(y_true: Sequence[float], y_pred: Sequence[float]) -> dict[str, float]:
    """Summarize the signed prediction-error distribution."""
    error = np.clip(np.asarray(y_pred, dtype="float64"), 0.0, None) - np.asarray(
        y_true, dtype="float64"
    )
    return {
        "mean_error": float(error.mean()),
        "std_error": float(error.std(ddof=0)),
        "p05": float(np.percentile(error, 5)),
        "p50": float(np.percentile(error, 50)),
        "p95": float(np.percentile(error, 95)),
        "late_fraction": float((error < 0).mean()),
    }
