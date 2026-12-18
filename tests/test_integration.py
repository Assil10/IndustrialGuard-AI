"""End-to-end integration checks over persisted artifacts and services."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from industrialguard.api.main import app
from industrialguard.api.service import _context
from industrialguard.config import PROJECT_ROOT
from industrialguard.dashboard import data

SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def _read(path):
    return json.loads((PROJECT_ROOT / path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("subset", SUBSETS)
def test_preprocessing_and_split_artifacts_exist(subset: str) -> None:
    prep = PROJECT_ROOT / "artifacts" / "experiments" / f"{subset}_preprocessing.json"
    manifest = PROJECT_ROOT / "artifacts" / "experiments" / f"{subset}_split_manifest.json"
    windows = PROJECT_ROOT / "data" / "processed" / f"{subset}_windows.npz"
    assert prep.exists()
    assert manifest.exists()
    assert windows.exists()

    payload = _read(prep.relative_to(PROJECT_ROOT))
    manifest_payload = _read(manifest.relative_to(PROJECT_ROOT))
    assert payload["n_features"] > 0
    assert payload["window_shapes"]["train"]["X"][1] == payload["config"]["sequence_length"]
    assert manifest_payload["strategy"] == "engine_grouped"
    assert set(manifest_payload["engine_ids"]) >= {"train", "calibration", "validation"}


@pytest.mark.parametrize("subset", ("FD001", "FD002", "FD003", "FD004"))
def test_model_comparison_artifacts_exist(subset: str) -> None:
    comparison = PROJECT_ROOT / "artifacts" / "experiments" / f"{subset}_baseline_comparison.json"
    assert comparison.exists()
    payload = _read(comparison.relative_to(PROJECT_ROOT))
    assert "xgboost" in payload["models"]
    assert payload["models"]["xgboost"]["test_metrics"]["mae"] is not None


def test_fd001_complete_artifact_chain() -> None:
    expected = [
        "artifacts/experiments/FD001_all_models.json",
        "artifacts/experiments/FD001_conformal.json",
        "artifacts/experiments/FD001_drift_report.json",
        "artifacts/experiments/FD001_retraining.json",
        "artifacts/experiments/FD001_api_smoke.json",
        "artifacts/registry/models.json",
        "artifacts/registry/retraining_history.json",
        "docs/RETRAINING.md",
        "docs/DRIFT_MONITORING.md",
        "docs/API.md",
        "docs/DASHBOARD.md",
    ]
    for relative in expected:
        assert (PROJECT_ROOT / relative).exists(), relative


def test_dashboard_loaders_cover_complete_fd001_chain() -> None:
    assert "FD001" in data.available_subsets()
    models = data.load_models("FD001")
    assert len(models) >= 4
    conformal = data.load_conformal("FD001")
    assert len(conformal) == 2
    drift = data.load_drift_scenarios("FD001")
    assert not drift.empty
    retraining = data.load_retraining("FD001")
    assert retraining["decision"] == "promoted"
    assert data.load_api_smoke("FD001")["endpoints"]["health"]["status_code"] == 200


def test_api_service_constructs_for_fd001() -> None:
    _context.cache_clear()
    with TestClient(app) as client:
        health = client.get("/health", params={"subset": "FD001"})
        drift = client.get("/drift/status", params={"subset": "FD001"})
        retraining = client.get("/retraining/status", params={"subset": "FD001"})
    assert health.status_code == 200
    assert health.json()["model_version"] == "v1.1.0"
    assert drift.status_code == 200
    assert drift.json()["available"] is True
    assert retraining.status_code == 200
    assert retraining.json()["last_decision"] == "promoted"
