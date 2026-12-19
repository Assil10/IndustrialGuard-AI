"""Integration tests for the FastAPI service using local demo artifacts."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from industrialguard.api.main import app
from industrialguard.api.service import _context
from industrialguard.config import PROJECT_ROOT, load_config
from industrialguard.data.pipeline import load_prepared

_ARTIFACTS = [
    PROJECT_ROOT / "artifacts" / "registry" / "models.json",
    PROJECT_ROOT / "artifacts" / "experiments" / "FD001_preprocessing.json",
    PROJECT_ROOT / "artifacts" / "experiments" / "FD001_conformal.json",
    PROJECT_ROOT / "models" / "FD001_xgboost.joblib",
    PROJECT_ROOT / "data" / "processed" / "FD001_windows.npz",
]

pytestmark = pytest.mark.skipif(
    not all(path.exists() for path in _ARTIFACTS),
    reason="API demo artifacts are not available",
)


@pytest.fixture(scope="module")
def client():
    _context.cache_clear()
    with TestClient(app) as test_client:
        yield test_client


def test_health_and_model_info(client):
    health = client.get("/health", params={"subset": "FD001"})
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["n_features"] == 18
    assert payload["sequence_length"] == 30
    assert set(payload["conformal_levels"]) == {"0.90", "0.95"}

    info = client.get("/model/info", params={"subset": "FD001"})
    assert info.status_code == 200
    assert info.json()["input_shape"] == [30, 18]
    assert info.json()["version"] == "v1.1.0"
    assert info.json()["manifest_path"] == "artifacts/registry/versions/FD001/v1.1.0/manifest.json"


def test_predict_returns_point_and_interval_estimates(client):
    prepared = load_prepared("FD001", data_config=load_config("data"))
    response = client.post(
        "/predict",
        json={
            "subset": "FD001",
            "windows": prepared["X_test"][:2].tolist(),
            "coverages": [0.90, 0.95],
        },
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["n_samples"] == 2
    assert len(payload["predictions"]) == 2
    assert all(value >= 0 for value in payload["predictions"])
    assert set(payload["intervals"]) == {"0.90", "0.95"}
    for interval in payload["intervals"].values():
        assert len(interval["lower"]) == 2
        assert len(interval["upper"]) == 2
        assert all(low <= high for low, high in zip(interval["lower"], interval["upper"]))


def test_invalid_window_shape_is_rejected(client):
    response = client.post(
        "/predict",
        json={"subset": "FD001", "windows": [[[1.0, 2.0]]], "coverages": [0.90]},
    )
    assert response.status_code == 400


def test_monitoring_endpoints(client):
    drift = client.get("/drift/status", params={"subset": "FD001"})
    assert drift.status_code == 200
    assert drift.json()["available"]

    retraining = client.get("/retraining/status", params={"subset": "FD001"})
    assert retraining.status_code == 200
    assert retraining.json()["last_decision"] == "promoted"


def test_drift_evaluate_endpoint(client):
    prepared = load_prepared("FD001", data_config=load_config("data"))
    response = client.post(
        "/drift/evaluate",
        json={"subset": "FD001", "windows": prepared["X_test"][:3].tolist()},
    )
    assert response.status_code == 200
    assert response.json()["summary"]["n_current_samples"] == 3
    assert response.json()["top_features"]

def test_invalid_coverage_and_nonfinite_are_rejected(client):
    import json as _json

    prepared = load_prepared("FD001")
    window = prepared["X_test"][0].astype(float).tolist()
    bad_cov = client.post("/predict", json={"subset": "FD001", "windows": [window], "coverages": [1.5]})
    assert bad_cov.status_code == 400
    window[0][0] = float("nan")
    bad_nan = client.post(
        "/predict",
        content=_json.dumps({"subset": "FD001", "windows": [window], "coverages": [0.9]}, allow_nan=True),
        headers={"content-type": "application/json"},
    )
    assert bad_nan.status_code == 400
    assert "non-finite" in bad_nan.json()["detail"]

