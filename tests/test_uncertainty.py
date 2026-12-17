"""Tests for conformal intervals and ensemble uncertainty."""

from __future__ import annotations

import numpy as np
import pytest

from industrialguard.config import Config, load_config
from industrialguard.uncertainty.conformal import (
    ConformalCalibrator,
    coverage_by_group,
    empirical_coverage,
    interval_width,
)
from industrialguard.uncertainty.ensembles import DeepEnsemble


def test_conformal_abs_residual_quantile_and_intervals():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    yhat = np.array([12.0, 17.0, 33.0, 38.0])  # residuals 2, 3, 3, 2
    calibrator = ConformalCalibrator(coverage=0.90).fit(y, yhat)
    assert calibrator.n_calibration == 4
    # ceil(5 * 0.90) = 5 -> largest absolute residual (finite-sample correction)
    assert calibrator.quantile == pytest.approx(3.0)

    lower, upper = calibrator.predict_interval(np.array([20.0, -5.0]))
    assert lower[0] == pytest.approx(17.0)
    assert upper[0] == pytest.approx(23.0)
    assert lower[1] == 0.0  # clipped at zero


def test_conformal_round_trip_serialization():
    calibrator = ConformalCalibrator(coverage=0.95).fit([1, 2, 3], [1.5, 2.5, 2.0])
    payload = calibrator.to_dict()
    restored = ConformalCalibrator.from_dict(payload)
    assert restored.quantile == pytest.approx(calibrator.quantile)
    assert restored.n_calibration == 3


def test_coverage_and_width_helpers():
    y = np.array([1.0, 5.0, 9.0])
    low = np.array([0.0, 4.0, 8.0])
    high = np.array([2.0, 6.0, 10.0])
    assert empirical_coverage(y, low, high) == 1.0
    assert np.allclose(interval_width(low, high), 2.0)
    frame = coverage_by_group(y, low, high, ["a", "a", "b"])
    assert frame.loc[0, "coverage"] == 1.0
    assert frame.loc[0, "n"] == 2


def test_conformal_requires_fit():
    with pytest.raises(RuntimeError):
        ConformalCalibrator().predict_interval([1, 2])


def test_deep_ensemble_mean_and_std(tmp_path):
    config: Config = load_config("training")
    config["models"] = {
        "lstm": {
            "enabled": True,
            "hidden_size": 4,
            "num_layers": 1,
            "learning_rate": 0.01,
            "device": "cpu",
            "seed": 42,
        }
    }
    config["runtime"] = {"checkpoint_dir": str(tmp_path / "ckpt"), "tensorboard_dir": str(tmp_path / "tb")}

    rng = np.random.default_rng(4)
    X = rng.normal(size=(24, 5, 2)).astype("float32")
    y = X[:, -1, 0] + 3
    prepared = {
        "X_train": X,
        "y_train": y,
        "X_validation": X,
        "y_validation": y,
        "X_calibration": X,
        "y_calibration": y,
        "X_test": X,
        "y_test": y,
    }

    ensemble = DeepEnsemble(
        subset="FDTEST",
        base_model="lstm",
        n_members=2,
        seeds=[1, 2],
        training_config=config,
    )
    ensemble.fit(prepared)
    assert ensemble.test_pred.shape == (24,)
    assert ensemble.test_std.shape == (24,)
    assert np.isfinite(ensemble.test_std).all()
    assert ensemble.summary["n_members"] == 2
