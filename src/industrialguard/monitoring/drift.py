"""Feature-distribution drift detection for windowed sensor data.

The reference distribution is fitted only on training engines. Each monitored batch is
compared with that frozen reference using:

- two-sample Kolmogorov-Smirnov tests with Benjamini-Hochberg FDR correction;
- Population Stability Index (PSI), a threshold-based effect-size measure;
- standardized mean shifts and standard-deviation ratios.
- optional Wasserstein distance when SciPy is available.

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
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]]) if edges.size > 2 else np.array([-np.inf, np.inf])

    ref_counts = np.histogram(ref, bins=edges)[0].astype("float64")
    cur_counts = np.histogram(cur, bins=edges)[0].astype("float64")
    ref_pct = np.clip(ref_counts / ref_counts.sum(), epsilon, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), epsilon, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _safe_wasserstein(reference: np.ndarray, current: np.ndarray) -> float:
    try:
        from scipy.stats import wasserstein_distance

        return float(wasserstein_distance(reference, current))
    except Exception:
        return float("nan")


class DriftMonitor:
    """Compare new batches to a frozen training reference.

    Thresholds are config-driven. A feature is flagged when at least one configured
    effect-size/statistical signal crosses its configured threshold. A batch alert is
    raised when the number of flagged features reaches ``min_alerting_features``.
    """

    def __init__(
        self,
        *,
        psi_threshold: float = 0.20,
        ks_alpha: float = 0.05,
        std_ratio_threshold: float = 0.25,
        standardized_mean_threshold: float = 0.25,
        wasserstein_threshold: float | None = None,
        psi_bins: int = 10,
        min_alerting_features: int = 1,
    ):
        self.psi_threshold = float(psi_threshold)
        self.ks_alpha = float(ks_alpha)
        self.std_ratio_threshold = float(std_ratio_threshold)
        self.standardized_mean_threshold = float(standardized_mean_threshold)
        self.wasserstein_threshold = None if wasserstein_threshold is None else float(wasserstein_threshold)
        self.psi_bins = int(psi_bins)
        self.min_alerting_features = max(1, int(min_alerting_features))
        self.reference: np.ndarray | None = None
        self.feature_names: list[str] = []

    @classmethod
    def from_config(cls, config) -> "DriftMonitor":
        return cls(
            psi_threshold=float(config.get_nested("drift.psi.threshold", 0.20)),
            ks_alpha=float(config.get_nested("drift.ks.alpha", 0.05)),
            std_ratio_threshold=float(config.get_nested("drift.thresholds.std_ratio_alert", config.get_nested("drift.thresholds.std_ratio_warn", 0.25))),
            standardized_mean_threshold=float(config.get_nested("drift.thresholds.standardized_mean", 0.25)),
            wasserstein_threshold=config.get_nested("drift.thresholds.wasserstein_alert", config.get_nested("drift.thresholds.wasserstein_warn", None)),
            psi_bins=int(config.get_nested("drift.psi.bins", 10)),
            min_alerting_features=int(config.get_nested("drift.min_alerting_features", 1)),
        )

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
            standardized_shift = float((cur_col.mean() - ref_col.mean()) / ref_std)
            std_ratio_change = float((cur_col.std(ddof=0) - ref_col.std(ddof=0)) / ref_std)
            psi = population_stability_index(ref_col, cur_col, bins=self.psi_bins)
            wasserstein = _safe_wasserstein(ref_col, cur_col)

            ks_flag = bool(np.isfinite(adjusted_p[index]) and adjusted_p[index] < self.ks_alpha)
            psi_flag = bool(np.isfinite(psi) and psi >= self.psi_threshold)
            mean_flag = bool(np.isfinite(standardized_shift) and abs(standardized_shift) >= self.standardized_mean_threshold)
            std_flag = bool(np.isfinite(std_ratio_change) and abs(std_ratio_change) >= self.std_ratio_threshold)
            wasserstein_flag = bool(
                self.wasserstein_threshold is not None
                and np.isfinite(wasserstein)
                and wasserstein >= float(self.wasserstein_threshold)
            )
            flagged = bool(ks_flag or psi_flag or mean_flag or std_flag or wasserstein_flag)

            rows.append(
                {
                    "feature": name,
                    "batch": batch_name,
                    "ks_statistic": float(stats[index]),
                    "ks_pvalue": float(raw_p[index]),
                    "ks_pvalue_adjusted": float(adjusted_p[index]),
                    "psi": float(psi),
                    "wasserstein": float(wasserstein) if np.isfinite(wasserstein) else None,
                    "reference_mean": float(ref_col.mean()),
                    "current_mean": float(cur_col.mean()),
                    "mean_shift": float(cur_col.mean() - ref_col.mean()),
                    "standardized_mean_shift": float(standardized_shift),
                    "std_reference": float(ref_col.std(ddof=0)),
                    "std_current": float(cur_col.std(ddof=0)),
                    "std_ratio_change": float(std_ratio_change),
                    "ks_flag": ks_flag,
                    "psi_flag": psi_flag,
                    "mean_shift_flag": mean_flag,
                    "std_ratio_flag": std_flag,
                    "wasserstein_flag": wasserstein_flag,
                    "drift_flag": flagged,
                    "flagged": flagged,  # compatibility alias
                }
            )

        frame = pd.DataFrame(rows)
        n_flagged = int(frame["drift_flag"].sum())
        summary = {
            "batch": batch_name,
            "batch_name": batch_name,
            "n_reference": int(len(self.reference)),
            "n_current": int(len(values)),
            "n_reference_samples": int(len(self.reference)),
            "n_current_samples": int(len(values)),
            "n_features": int(values.shape[1]),
            "n_drifted_features": n_flagged,
            "n_flagged": n_flagged,
            "drifted_fraction": float(n_flagged / len(frame)) if len(frame) else 0.0,
            "max_psi": float(frame["psi"].max()) if not frame.empty else 0.0,
            "mean_psi": float(frame["psi"].mean()) if not frame.empty else 0.0,
            "min_adjusted_pvalue": float(frame["ks_pvalue_adjusted"].min()) if not frame.empty else 1.0,
            "max_ks_statistic": float(frame["ks_statistic"].max()) if not frame.empty else 0.0,
            "mean_standardized_shift": float(frame["standardized_mean_shift"].abs().mean()) if not frame.empty else 0.0,
            "batch_drift_detected": bool(n_flagged >= self.min_alerting_features),
            "psi_threshold": self.psi_threshold,
            "ks_alpha": self.ks_alpha,
            "std_ratio_threshold": self.std_ratio_threshold,
            "standardized_mean_threshold": self.standardized_mean_threshold,
            "wasserstein_threshold": self.wasserstein_threshold,
            "min_alerting_features": int(self.min_alerting_features),
            "thresholds": {
                "psi": self.psi_threshold,
                "pvalue": self.ks_alpha,
                "std_ratio": self.std_ratio_threshold,
                "standardized_mean_shift": self.standardized_mean_threshold,
                "wasserstein": self.wasserstein_threshold,
                "min_alerting_features": int(self.min_alerting_features),
            },
            "caveat": "Marginal feature drift; not a claim about predictive degradation.",
        }
        return {"summary": summary, "features": frame}
