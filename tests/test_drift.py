"""Tests for drift statistics, synthetic shifts and online change detection."""

from __future__ import annotations

import numpy as np
import pytest

from industrialguard.monitoring.drift import (
    DriftMonitor,
    benjamini_hochberg,
    population_stability_index,
    summarize_windows,
)
from industrialguard.monitoring.simulation import apply_shift, run_adwin_on_errors, simulate_scenarios


def test_summarize_windows_reduces_timesteps():
    windows = np.arange(24, dtype="float64").reshape(2, 3, 4)
    summarized = summarize_windows(windows)
    assert summarized.shape == (2, 8)
    assert np.allclose(summarized[0, :4], windows[0].mean(axis=0))
    assert np.allclose(summarized[0, 4:], windows[0].std(axis=0))


def test_benjamini_hochberg_adjustment():
    adjusted = benjamini_hochberg([0.01, 0.02, 0.03])
    assert np.allclose(adjusted, [0.03, 0.03, 0.03])
    assert np.allclose(benjamini_hochberg([]), [])


def test_population_stability_index_zero_for_identical_and_positive_for_shift():
    rng = np.random.default_rng(5)
    reference = rng.normal(size=2000)
    assert population_stability_index(reference, reference.copy()) == pytest.approx(0.0)
    shifted = reference + 1.0
    assert population_stability_index(reference, shifted) > 0.2
    assert population_stability_index(np.full(50, 3.0), np.full(50, 3.0)) == 0.0


def test_drift_monitor_flags_injected_shift():
    rng = np.random.default_rng(9)
    reference = rng.normal(size=(800, 3))
    current = rng.normal(loc=1.0, scale=1.0, size=(300, 3))
    monitor = DriftMonitor().fit_reference(reference, ["a", "b", "c"])
    report = monitor.evaluate(current, batch_name="shifted")
    assert report["summary"]["batch_drift_detected"]
    assert report["summary"]["n_drifted_features"] == 3
    assert list(report["features"]["feature"]) == ["a", "b", "c"]

def test_min_alerting_features_controls_batch_alert():
    rng = np.random.default_rng(9)
    reference = rng.normal(size=(800, 3))
    # shift only one feature mildly
    current = reference[:300].copy()
    current[:, 0] = current[:, 0] + 2.0
    monitor = DriftMonitor(psi_threshold=0.2, ks_alpha=0.05, min_alerting_features=2).fit_reference(reference, ["a", "b", "c"])
    report = monitor.evaluate(current, batch_name="partial")
    assert report["summary"]["n_flagged"] >= 1
    assert report["summary"]["batch_drift_detected"] is False
    monitor2 = DriftMonitor(psi_threshold=0.2, ks_alpha=0.05, min_alerting_features=1).fit_reference(reference, ["a", "b", "c"])
    report2 = monitor2.evaluate(current, batch_name="partial")
    assert report2["summary"]["batch_drift_detected"] is True



def test_apply_shift_is_seeded_and_leaves_settings_untouched():
    windows = np.zeros((4, 6, 5), dtype="float32")
    windows[:, :, 3:] = 1.0
    first = apply_shift(windows, scenario="mean_shift", severity="moderate", rng=np.random.default_rng(1))
    second = apply_shift(windows, scenario="mean_shift", severity="moderate", rng=np.random.default_rng(1))
    assert np.array_equal(first, second)
    assert np.allclose(first[:, :, :3], windows[:, :, :3])
    assert np.allclose(first[:, :, 3:], 1.6, atol=1e-6)
    with pytest.raises(ValueError):
        apply_shift(windows, scenario="unknown", severity="mild", rng=np.random.default_rng(1))


def test_adwin_detects_step_change_in_error_stream():
    stream = [0.0] * 120 + [5.0] * 120
    result = run_adwin_on_errors(
        stream, delta=0.001, min_window_length=10, transition_index=120
    )
    assert result["n_detections"] >= 1
    assert 120 <= result["first_detection_index"] < 240
    assert result["detection_delay"] >= 0
    assert result["mean_after"] > result["mean_before"]


class _DummyModel:
    def predict(self, windows):
        return np.full(len(windows), 50.0, dtype="float32")


class _DummyCalibrator:
    def predict_interval(self, pred):
        pred = np.asarray(pred, dtype="float64")
        return pred - 10, pred + 10


def test_simulate_scenarios_reports_drift_and_metric_changes():
    rng = np.random.default_rng(2)
    reference_windows = rng.normal(size=(300, 4, 5))
    reference = summarize_windows(reference_windows)
    windows = rng.normal(size=(20, 4, 5)).astype("float32")
    monitor = DriftMonitor().fit_reference(reference)
    results, feature_rows = simulate_scenarios(
        clean_windows=windows,
        y_true=np.full(20, 48.0),
        model=_DummyModel(),
        calibrator=_DummyCalibrator(),
        monitor=monitor,
        scenarios=("mean_shift",),
        severities=("mild", "severe"),
        seed=3,
    )
    assert "baseline_unshifted_test" in results
    assert results["mean_shift_severe"]["metrics"]["mae"] > 0
    assert results["mean_shift_severe"]["drift"]["max_psi"] > 0
    assert feature_rows
