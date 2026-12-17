"""Controlled covariate-shift scenarios and online error-change detection."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .drift import DriftMonitor, summarize_windows

SEVERITY_SCALE = {
    "none": 0.0,
    "mild": 0.25,
    "moderate": 0.60,
    "severe": 1.20,
}


def apply_shift(
    windows: np.ndarray,
    *,
    scenario: str,
    severity: str,
    rng: np.random.Generator,
    n_setting_columns: int = 3,
) -> np.ndarray:
    """Apply a deterministic-seeded synthetic covariate shift to window arrays.

    Operating settings are left unchanged; stress is applied to sensor channels only.
    The caller supplies the random generator, so every scenario is reproducible.
    """
    arr = np.asarray(windows, dtype="float32").copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows, got shape {arr.shape}")
    scale = SEVERITY_SCALE.get(severity)
    if scale is None:
        raise ValueError(f"Unknown severity: {severity}")
    if scale == 0.0:
        return arr

    sensors = arr[:, :, n_setting_columns:]
    key = scenario.lower()
    if key == "gaussian_noise":
        sensors += rng.normal(0.0, scale, size=sensors.shape).astype("float32")
    elif key == "mean_shift":
        sensors += np.float32(scale)
    elif key == "sensor_scale":
        sensors *= np.float32(1.0 + scale)
    elif key == "sensor_dropout":
        drop_count = min(sensors.shape[2], max(1, int(round(scale * sensors.shape[2]))))
        drop_indices = rng.choice(sensors.shape[2], size=drop_count, replace=False)
        sensors[:, :, drop_indices] = 0.0  # zero in standardized feature space
    elif key == "mixed":
        sensors += rng.normal(0.0, 0.5 * scale, size=sensors.shape).astype("float32")
        sensors += np.float32(0.5 * scale)
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return arr


def run_adwin_on_errors(
    errors: Iterable[float],
    *,
    delta: float = 0.002,
    min_window_length: int = 30,
    transition_index: int | None = None,
) -> dict:
    """Detect a change in an error stream with River's ADWIN detector.

    ``transition_index`` is the known boundary between the reference and shifted
    segments; it is used only to summarize before/after means, never by the detector.
    """
    from river import drift

    values = np.asarray(list(errors), dtype="float64")
    if values.size < 2:
        raise ValueError("At least two errors are required")
    detector = drift.ADWIN(delta=float(delta), min_window_length=int(min_window_length))
    detections: list[int] = []
    for index, error in enumerate(values):
        detector.update(float(error))
        if detector.drift_detected:
            detections.append(index)

    first = detections[0] if detections else None
    boundary = int(transition_index) if transition_index is not None else first
    result = {
        "n_observations": int(values.size),
        "n_detections": int(len(detections)),
        "detection_indices": detections,
        "first_detection_index": first,
        "transition_index": transition_index,
        "detection_delay": int(first - transition_index)
        if first is not None and transition_index is not None
        else None,
        "min_window_length": int(min_window_length),
        "delta": float(delta),
    }
    if boundary is not None and 0 < boundary < values.size:
        before = values[:boundary]
        after = values[boundary:]
        result["mean_before"] = float(before.mean())
        result["mean_after"] = float(after.mean())
        result["relative_change"] = float((after.mean() - before.mean()) / (before.mean() or 1.0))
    else:
        result["mean_before"] = float(values.mean())
        result["mean_after"] = None
        result["relative_change"] = None
    return result


def simulate_scenarios(
    *,
    clean_windows: np.ndarray,
    y_true: np.ndarray,
    model,
    calibrator,
    monitor: DriftMonitor,
    scenarios: Iterable[str] = ("gaussian_noise", "mean_shift", "sensor_scale", "sensor_dropout", "mixed"),
    severities: Iterable[str] = ("mild", "moderate", "severe"),
    seed: int = 42,
) -> tuple[dict, list[dict]]:
    """Evaluate drift metrics and predictive impact for each shift scenario."""
    results: dict[str, dict] = {}
    feature_rows: list[dict] = []
    baseline_clean = dict(
        _evaluate_shifted(
            clean_windows,
            y_true=y_true,
            model=model,
            calibrator=calibrator,
            monitor=monitor,
            batch_name="baseline_unshifted_test",
        )
    )
    results["baseline_unshifted_test"] = baseline_clean

    for scenario in scenarios:
        for severity in severities:
            if severity == "none":
                continue
            rng = np.random.default_rng(seed)
            shifted = apply_shift(
                clean_windows, scenario=scenario, severity=severity, rng=rng
            )
            name = f"{scenario}_{severity}"
            record = dict(
                _evaluate_shifted(
                    shifted,
                    y_true=y_true,
                    model=model,
                    calibrator=calibrator,
                    monitor=monitor,
                    batch_name=name,
                )
            )
            record["scenario"] = scenario
            record["severity"] = severity
            record["delta_mae_vs_baseline"] = float(
                record["metrics"]["mae"] - baseline_clean["metrics"]["mae"]
            )
            record["delta_coverage_vs_baseline"] = float(
                record["conformal"]["empirical_coverage"]
                - baseline_clean["conformal"]["empirical_coverage"]
            )
            results[name] = record
            for row in record["features"].to_dict(orient="records"):
                feature_rows.append(row)
    return results, feature_rows


def _evaluate_shifted(
    windows: np.ndarray,
    *,
    y_true: np.ndarray,
    model,
    calibrator,
    monitor: DriftMonitor,
    batch_name: str,
) -> dict:
    from ..evaluation.metrics import regression_metrics

    report = monitor.evaluate(summarize_windows(windows), batch_name=batch_name)
    prediction = np.clip(model.predict(windows), 0.0, None)
    lower, upper = calibrator.predict_interval(prediction)
    covered = (np.asarray(y_true) >= lower) & (np.asarray(y_true) <= upper)
    return {
        "metrics": regression_metrics(y_true, prediction),
        "conformal": {
            "empirical_coverage": float(covered.mean()),
            "mean_interval_width": float(np.mean(upper - lower)),
        },
        "drift": report["summary"],
        "features": report["features"],
    }
