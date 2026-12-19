"""Split conformal prediction for RUL intervals.

Calibration scores are computed on engines disjoint from model training and from the
official test set. Under exchangeability, split conformal prediction gives finite-sample
marginal coverage. It does **not** guarantee coverage under arbitrary distribution shift.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


def _finite_sample_quantile(scores: np.ndarray, coverage: float) -> float:
    """Return the split-conformal quantile with finite-sample correction.

    For n calibration scores and target coverage ``1-alpha``, split conformal uses
    the order statistic ``k = ceil((n+1)(1-alpha))`` (1-indexed). This gives the
    standard finite-sample marginal coverage guarantee under exchangeability.

    Edge case: when ``k > n`` (for example n=4, coverage=0.90 => k=5), there is no
    finite empirical order statistic large enough to guarantee coverage, so the
    correct quantile is ``+inf``. Returning the maximum score would silently
    under-cover.
    """
    if not 0 < float(coverage) < 1:
        raise ValueError("coverage must be in (0, 1)")
    scores = np.asarray(scores, dtype="float64")
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("No finite calibration scores")

    # Coverage is 1-alpha, so the conformal rank is ceil((n+1)*coverage).
    n = int(scores.size)
    k = int(math.ceil((n + 1) * float(coverage)))
    if k <= 0:
        return float(np.sort(scores)[0])
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


class ConformalCalibrator:
    """Absolute-residual split conformal calibrator.

    Lower and upper bounds are symmetric around the point prediction. Bounds are
    clipped at zero because RUL cannot be negative.

    The calibrator is a pure statistical object: it does not know which model
    produced the predictions. Callers must persist/load it together with the
    model version that generated ``yhat_calibration``.
    """

    def __init__(self, *, coverage: float = 0.90, clip_lower_at_zero: bool = True):
        self.coverage = float(coverage)
        self.clip_lower_at_zero = bool(clip_lower_at_zero)
        self.quantile: float | None = None
        self.n_calibration: int | None = None

    def fit(self, y_calibration: Sequence[float], yhat_calibration: Sequence[float]) -> "ConformalCalibrator":
        """Compute the calibration residual quantile."""
        true = np.asarray(y_calibration, dtype="float64")
        pred = np.asarray(yhat_calibration, dtype="float64")
        if true.shape != pred.shape:
            raise ValueError(f"Shape mismatch: true={true.shape}, pred={pred.shape}")
        scores = np.abs(true - pred)
        self.quantile = _finite_sample_quantile(scores, self.coverage)
        self.n_calibration = int(len(scores))
        return self

    def predict_interval(
        self, yhat: Sequence[float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` intervals for point predictions."""
        if self.quantile is None:
            raise RuntimeError("Calibrator must be fitted before predict_interval")
        pred = np.asarray(yhat, dtype="float64")
        lower = pred - self.quantile
        upper = pred + self.quantile
        if self.clip_lower_at_zero:
            lower = np.clip(lower, 0.0, None)
        return lower, upper

    def to_dict(self) -> dict:
        """Serialize calibration metadata."""
        return {
            "method": "split_conformal_absolute_residual",
            "coverage": self.coverage,
            "alpha": 1.0 - self.coverage,
            "quantile": self.quantile,
            "n_calibration": self.n_calibration,
            "clip_lower_at_zero": self.clip_lower_at_zero,
            "finite_sample_correction": "ceil((n+1)*(1-alpha)) order statistic",
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ConformalCalibrator":
        """Restore a calibrator from serialized metadata."""
        calibration = cls(
            coverage=float(payload["coverage"]),
            clip_lower_at_zero=bool(payload.get("clip_lower_at_zero", True)),
        )
        calibration.quantile = float(payload["quantile"])
        calibration.n_calibration = int(payload["n_calibration"])
        return calibration


def empirical_coverage(
    y_true: Sequence[float], lower: Sequence[float], upper: Sequence[float]
) -> float:
    """Fraction of observations inside their prediction intervals."""
    true = np.asarray(y_true, dtype="float64")
    low = np.asarray(lower, dtype="float64")
    high = np.asarray(upper, dtype="float64")
    if not (true.shape == low.shape == high.shape):
        raise ValueError("y_true, lower and upper must have the same shape")
    return float(((true >= low) & (true <= high)).mean())


def interval_width(lower: Sequence[float], upper: Sequence[float]) -> np.ndarray:
    """Return interval widths."""
    low = np.asarray(lower, dtype="float64")
    high = np.asarray(upper, dtype="float64")
    if low.shape != high.shape:
        raise ValueError("lower and upper must have the same shape")
    return high - low


def operating_condition_groups(
    subset: str,
    engine_ids: Sequence[int],
    *,
    data_config=None,
    n_bins: int = 3,
) -> pd.Series:
    """Assign engines to operating-condition proxy bins using final-cycle setting_1.

    C-MAPSS operating conditions are combinations of three settings. A quantile bin on
    ``setting_1`` is a transparent proxy for regime comparison; it is not the official
    six-condition label. Results are reported as a proxy for robustness analysis.
    """
    from ..config import load_config
    from ..data.parser import load_subset

    config = data_config or load_config("data")
    tables = load_subset(subset, raw_dir=config.path("paths.raw_dir"))
    test = tables["test"]
    final = test.sort_values("cycle").groupby("engine_id", as_index=False).tail(1)
    final = final.set_index("engine_id")
    values = final.loc[list(engine_ids), "setting_1"].astype("float64")
    if values.nunique() <= 1:
        return pd.Series(["single_condition"] * len(values), index=values.index)
    try:
        labels = pd.qcut(values, q=n_bins, labels=[f"q{i+1}" for i in range(n_bins)], duplicates="drop")
    except ValueError:
        labels = pd.cut(values, bins=n_bins, labels=[f"q{i+1}" for i in range(n_bins)])
    return pd.Series(labels.astype(str).to_numpy(), index=values.index)


def coverage_by_group(
    y_true: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    groups: Iterable,
) -> pd.DataFrame:
    """Compute coverage and mean width for each group (e.g. engine or condition)."""
    frame = pd.DataFrame(
        {
            "group": list(groups),
            "y_true": np.asarray(y_true, dtype="float64"),
            "lower": np.asarray(lower, dtype="float64"),
            "upper": np.asarray(upper, dtype="float64"),
        }
    )
    frame["covered"] = (frame["y_true"] >= frame["lower"]) & (frame["y_true"] <= frame["upper"])
    frame["width"] = frame["upper"] - frame["lower"]
    return (
        frame.groupby("group", sort=True)
        .agg(n=("covered", "size"), coverage=("covered", "mean"), mean_width=("width", "mean"))
        .reset_index()
    )
