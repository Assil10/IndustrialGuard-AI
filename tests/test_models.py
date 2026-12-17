"""Tests for evaluation metrics and baseline model wrappers."""

from __future__ import annotations

import numpy as np
import pytest

from industrialguard.evaluation.metrics import (
    nasa_score,
    per_engine_metrics,
    regression_metrics,
    residual_summary,
)
from industrialguard.models.sklearn_models import (
    FlattenedSklearnModel,
    build_sklearn_estimator,
    flatten_windows,
)


def test_nasa_score_penalizes_over_prediction_more():
    true = np.array([50.0])
    under_prediction = nasa_score(true, np.array([40.0]))  # d = -10
    over_prediction = nasa_score(true, np.array([60.0]))  # d = +10
    assert over_prediction > under_prediction > 0
    assert nasa_score([10, 20], [10, 20]) == pytest.approx(0.0)


def test_regression_metrics_and_residual_summary():
    y = np.array([10.0, 20.0, 30.0])
    pred = np.array([12.0, 18.0, 35.0])
    metrics = regression_metrics(y, pred)
    assert set(metrics) >= {"mae", "rmse", "nasa_score", "bias", "r2", "n"}
    assert metrics["n"] == 3
    assert metrics["mae"] == pytest.approx(3.0)
    assert metrics["bias"] == pytest.approx(5 / 3)
    summary = residual_summary(y, pred)
    assert summary["late_fraction"] == pytest.approx(1 / 3)


def test_per_engine_metrics_groups_correctly():
    y = np.array([10.0, 20.0, 30.0, 40.0])
    pred = np.array([11.0, 19.0, 32.0, 38.0])
    engines = [1, 1, 2, 2]
    frame = per_engine_metrics(y, pred, engines)
    assert frame["engine_id"].tolist() == [1, 2]
    assert frame.loc[0, "n"] == 2
    assert frame.loc[1, "mae"] == pytest.approx(2.0)


def test_flatten_windows_shape():
    windows = np.zeros((7, 5, 4), dtype="float32")
    assert flatten_windows(windows).shape == (7, 20)
    with pytest.raises(ValueError):
        flatten_windows(np.zeros((7, 4)))


@pytest.mark.parametrize("name", ["rf", "xgb"])
def test_baseline_fit_predict_save_load(tmp_path, name):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(40, 6, 3)).astype("float32")
    y = X[:, -1, 0] * 10 + 30

    params = {"n_estimators": 5, "random_state": 42}
    if name == "xgb":
        params.update({"max_depth": 2, "learning_rate": 0.1, "objective": "reg:squarederror"})
    estimator = build_sklearn_estimator(name, params)
    model = FlattenedSklearnModel(estimator, name=name)
    model.fit(X, y)

    pred = model.predict(X)
    assert pred.shape == (40,)
    assert np.isfinite(pred).all()
    metrics = regression_metrics(y, pred)
    assert np.isfinite(metrics["mae"])

    path = tmp_path / f"{name}.joblib"
    model.save(path)
    loaded = FlattenedSklearnModel.load(path)
    assert np.allclose(loaded.predict(X), pred)
