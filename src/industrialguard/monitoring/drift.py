"""Feature-distribution drift detection for windowed sensor data.

The reference distribution is fitted only on training engines. Each monitored batch is
compared with that frozen reference using:

- two-sample Kolmogorov-Smirnov tests with Benjamini-Hochberg FDR correction;
- Population Stability Index (PSI), a threshold-based effect-size measure;
- standardized mean shifts and standard-deviation ratios.

These are marginal feature tests. They do not model correlations between sensors and do
not by themselves establish that predictive performance has degraded.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def summarize_windows(windows: np.ndarray) -> np.ndarray:
    """Reduce ``(n, timesteps, features)`` windows to per-window mean/std features."""
    arr = np.asarray(windows, dtype="float64")
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows, got shape {arr.shape}")
    means = arr.mean(axis=1)
    stds = arr.std(axis=1, ddof=0)
    return np.concatenate([means, stds], axis=1)


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values."""
    values = np.asarray(pvalues, dtype="float64")
    if values.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    n = values.size
    if n == 0:
        return values.copy()
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result = np.empty(n, dtype="float64")
    result[order] = np.clip(adjusted, 0.0, 1.0)
    return result


def population_stability_index(
    reference: Sequence[float],
    current: Sequence[float],
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    """Compute PSI using quantile edges learned from the reference sample."""
    if bins < 2:
        raise ValueError("bins must be >= 2")
    ref = np.asarray(reference, dtype="float64")
    cur = np.asarray(current, dtype="float64")
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("reference and current must contain finite values")

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if edges.size < 2:
        return 0.0
    # Expand outermost edges so every finite observation falls inside a bin.
    edges = np.concatenate(
        [[-np.inf], edges[1:-1], [np.inf]]
    ) if edges.size > 2 else np.array([-np.inf, np.inf])

    ref_counts = np.histogram(ref, bins=edges)[0].astype("float64")
    cur_counts = np.histogram(cur, bins=edges)[0].astype("float64")
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


class DriftMonitor:
    """Compare monitored feature batches against a frozen training reference."""

    def __init__(
        self,
        *,
        psi_threshold: float = 0.20,
        pvalue_threshold: float = 0.05,
        standardized_mean_threshold: float = 0.10,
        psi_bins: int = 10,
    ):
        self.psi_threshold = float(psi_threshold)
        self.pvalue_threshold = float(pvalue_threshold)
        self.std_mean_threshold = float(standardized_mean_threshold)
        self.psi_bins = int(psi_bins)
        self.reference: np.ndarray | None = None
        self.feature_names: list[str] | None = None

    def fit_reference(self, features: np.ndarray, feature_names: Sequence[str] | None = None) -> "DriftMonitor":
        """Freeze the reference sample (training engines only)."""
        values = np.asarray(features, dtype="float64")
        if values.ndim != 2:
            raise ValueError(f"Expected 2D reference features, got shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Reference features contain non-finite values")
        self.reference = values
        if feature_names is None:
            self.feature_names = [f"f{i}" for i in range(values.shape[1])]
        else:
            if len(feature_names) != values.shape[1]:
                raise ValueError("feature_names length must match reference columns")
            self.feature_names = [str(name) for name in feature_names]
        return self

    def evaluate(self, current: np.ndarray, *, batch_name: str = "batch") -> dict:
        """Return a feature-level drift report for one monitored batch."""
        if self.reference is None or self.feature_names is None:
            raise RuntimeError("fit_reference must be called before evaluate")
        values = np.asarray(current, dtype="float64")
        if values.ndim != 2 or values.shape[1] != self.reference.shape[1]:
            raise ValueError(f"Expected {self.reference.shape[1]} columns, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("Current features contain non-finite values")

        raw_p: list[float] = []
        stats: list[float] = []
        for index in range(values.shape[1]):
            stat, pvalue = ks_2samp(self.reference[:, index], values[:, index], mode="auto")
            stats.append(float(stat))
            raw_p.append(float(pvalue))
        adjusted_p = benjamini_hochberg(raw_p)

        rows: list[dict] = []
        for index, name in enumerate(self.feature_names):
            ref_col = self.reference[:, index]
            cur_col = values[:, index]
            ref_std = float(ref_col.std(ddof=0)) or 1.0
            standardized_shift = float(abs(cur_col.mean() - ref_col.mean()) / ref_std)
            psi = population_stability_index(
                ref_col, cur_col, bins=self.psi_bins
            )
            significant = bool(
                adjusted_p[index] < self.pvalue_threshold
                and stats[index] >= 0.10
            )
            flagged = bool(significant or psi >= self.psi_threshold)
            rows.append(
                {
                    "feature": name,
                    "batch": batch_name,
                    "ks_statistic": stats[index],
                    "ks_pvalue": raw_p[index],
                    "ks_pvalue_adjusted": float(adjusted_p[index]),
                    "psi": psi,
                    "reference_mean": float(ref_col.mean()),
                    "current_mean": float(cur_col.mean()),
                    "standardized_mean_shift": standardized_shift,
                    "std_ratio": float(cur_col.std(ddof=0) / ref_std),
                    "drift_flag": flagged,
                }
            )

        frame = pd.DataFrame(rows)
        n_flagged = int(frame["drift_flag"].sum())
        summary = {
            "batch": batch_name,
            "n_reference_samples": int(len(self.reference)),
            "n_current_samples": int(len(values)),
            "n_features": int(values.shape[1]),
            "n_drifted_features": n_flagged,
            "drifted_fraction": float(n_flagged / len(frame)),
            "max_psi": float(frame["psi"].max()),
            "mean_psi": float(frame["psi"].mean()),
            "min_adjusted_pvalue": float(frame["ks_pvalue_adjusted"].min()),
            "max_ks_statistic": float(frame["ks_statistic"].max()),
            "mean_standardized_shift": float(frame["standardized_mean_shift"].mean()),
            "batch_drift_detected": bool(n_flagged > 0),
            "thresholds": {
                "psi": self.psi_threshold,
                "pvalue": self.pvalue_threshold,
                "standardized_mean_shift_for_significance": self.std_mean_threshold,
            },
            "caveat": "Marginal feature drift; not a claim about predictive degradation.",
        }
        return {"summary": summary, "features": frame}
