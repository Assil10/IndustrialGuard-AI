"""Tests for validation gates, registry and the retraining episode."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from industrialguard.config import load_config
from industrialguard.retraining.gates import evaluate_gates
from industrialguard.retraining.pipeline import run_retraining, select_validation_subgroups
from industrialguard.retraining.registry import ModelRegistry, rollback_to_previous


def _windows(engine_ids, *, n_cycles=12, n_features=4, rng=None):
    rng = rng or np.random.default_rng(1)
    n = len(engine_ids) * n_cycles
    X = rng.normal(size=(n, 6, n_features)).astype("float32")
    y = np.full(n, 50.0, dtype="float32")
    meta = pd.DataFrame({"engine_id": np.repeat(engine_ids, n_cycles)})
    return X, y, meta


class _DummyModel:
    def __init__(self, offset: float):
        self.offset = float(offset)

    def predict(self, X):
        return np.full(len(X), 50.0 + self.offset, dtype="float32")

    def save(self, path):
        target = Path(path)
        target.write_text(f"offset={self.offset}", encoding="utf-8")
        return target


def _configs(tmp_path: Path):
    data_cfg = load_config("data")
    data_cfg["paths"] = {
        "raw_dir": str(tmp_path / "raw"),
        "processed_dir": str(tmp_path / "processed"),
        "artifacts_dir": str(tmp_path / "artifacts"),
    }
    retrain_cfg = load_config("retraining")
    retrain_cfg["champion"] = {
        "registry_path": str(tmp_path / "registry" / "models.json"),
        "initial_version": "v1.0.0",
    }
    retrain_cfg["triggers"] = {
        "require_drift_alert": True,
        "min_new_labeled_engines": 5,
        "min_new_labeled_rows": 10,
        "cooldown_hours": 24,
    }
    retrain_cfg["validation_gates"] = {
        "max_mae_increase": 0.05,
        "max_rmse_increase": 0.05,
        "max_nasa_score_increase": 0.10,
        "min_empirical_coverage_90": 0.85,
        "min_eval_engines": 5,
        "require_uncertainty_check": True,
    }
    retrain_cfg["pipeline"] = {
        "candidate_model": "xgboost",
        "train_new_model": True,
        "new_labeled_engines": 5,
        "require_primary_improvement": True,
        "candidate_seed": 202,
        "candidate_artifact_dir": str(tmp_path / "models"),
        "versions_dir": str(tmp_path / "registry" / "versions"),
        "figures_dir": str(tmp_path / "figures"),
        "history_path": str(tmp_path / "registry" / "history.json"),
        "approval_required": True,
        "rollback_on_gate_failure": True,
        "seed": 42,
    }
    return data_cfg, retrain_cfg


def _prepared():
    rng = np.random.default_rng(3)
    X_train, y_train, _ = _windows(range(1, 11), rng=rng)
    X_cal, y_cal, _ = _windows(range(11, 16), rng=rng)
    X_val, y_val, val_meta = _windows(range(16, 26), rng=rng)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_calibration": X_cal,
        "y_calibration": y_cal,
        "X_validation": X_val,
        "y_validation": y_val,
        "metadata": {"validation": val_meta},
    }


def test_select_validation_subgroups_is_disjoint_and_seeded():
    manifest = {"engine_ids": {"validation": list(range(16, 26))}}
    first = select_validation_subgroups(manifest, n_new_engines=5, seed=42)
    second = select_validation_subgroups(manifest, n_new_engines=5, seed=42)
    assert first == second
    assert len(first["new_labeled"]) == 5
    assert len(first["gate"]) == 5
    assert set(first["new_labeled"]).isdisjoint(first["gate"])


def test_gates_accept_better_and_reject_worse_challenger():
    config = load_config("retraining")
    champion = {"mae": 10.0, "rmse": 12.0, "nasa_score": 3.0}
    better = {"mae": 8.0, "rmse": 10.0, "nasa_score": 2.0}
    worse = {"mae": 20.0, "rmse": 25.0, "nasa_score": 9.0}
    kwargs = {
        "champion_coverage": 0.95,
        "challenger_coverage": 0.94,
        "n_gate_engines": 8,
        "config": config,
    }
    assert evaluate_gates(champion, better, **kwargs)["passed"]
    failed = evaluate_gates(champion, worse, **kwargs)
    assert not failed["passed"]
    assert "mae_non_inferior" in failed["failed_gates"]


def _write_manifest(tmp_path: Path, subset: str, version: str, model: str = "xgboost") -> Path:
    vdir = tmp_path / "registry" / "versions" / subset / version
    vdir.mkdir(parents=True, exist_ok=True)
    model_path = vdir / f"{subset}_{model}_{version}.joblib"
    model_path.write_text("dummy", encoding="utf-8")
    cal_path = vdir / "conformal_0.90.json"
    cal_path.write_text('{"model_version":"%s","model":"%s","calibration":{"coverage":0.9,"quantile":1.0,"n_calibration":10,"method":"abs_residual_split_conformal"}}' % (version, model), encoding="utf-8")
    manifest = vdir / "manifest.json"
    manifest.write_text(
        '{"version":"%s","subset":"%s","model_name":"%s","model_path":"%s","calibration_path":"%s","feature_columns":["a"],"sequence_length":5,"n_features":1}'
        % (version, subset, model, str(model_path).replace("\\", "/"), str(cal_path).replace("\\", "/")),
        encoding="utf-8",
    )
    return manifest


def test_registry_promotion_and_rollback(tmp_path):
    registry = ModelRegistry(tmp_path / "models.json")
    m1 = _write_manifest(tmp_path, "FDTEST", "v1.0.0")
    m2 = _write_manifest(tmp_path, "FDTEST", "v1.1.0")
    m3 = _write_manifest(tmp_path, "FDTEST", "v1.2.0")
    registry.initialize(
        "FDTEST",
        {"model": "xgboost", "version": "v1.0.0", "metrics": {"mae": 10.0}, "manifest_path": str(m1), "model_path": str(m1.parent / "FDTEST_xgboost_v1.0.0.joblib")},
    )
    registry.promote("FDTEST", {"model": "xgboost", "version": "v1.1.0", "metrics": {"mae": 9.0}, "manifest_path": str(m2), "model_path": str(m2.parent / "FDTEST_xgboost_v1.1.0.joblib")})
    registry.promote("FDTEST", {"model": "xgboost", "version": "v1.2.0", "metrics": {"mae": 8.0}, "manifest_path": str(m3), "model_path": str(m3.parent / "FDTEST_xgboost_v1.2.0.joblib")})
    assert registry.champion("FDTEST")["version"] == "v1.2.0"
    restored = rollback_to_previous(registry, "FDTEST")
    assert restored["version"] == "v1.1.0"
    assert registry.champion("FDTEST")["version"] == "v1.1.0"
    assert "manifest_path" in registry.champion("FDTEST")


def test_retraining_promotes_approved_challenger(tmp_path):
    data_cfg, retrain_cfg = _configs(tmp_path)
    manifest = {"engine_ids": {"validation": list(range(16, 26))}}
    drift_summary = {
        "scenarios": {
            "official_test_unshifted": {"drift": {"batch_drift_detected": True}}
        }
    }
    prepared = _prepared()
    prepared["summary"] = {"feature_columns": ["a","b","c","d"], "config": {"sequence_length": 6}, "n_features": 4}
    record = run_retraining(
        "FDTEST",
        data_config=data_cfg,
        training_config=load_config("training"),
        retraining_config=retrain_cfg,
        approve=True,
        prepared=prepared,
        manifest=manifest,
        drift_summary=drift_summary,
        champion_model=_DummyModel(10),
        candidate_factory=lambda *args: _DummyModel(1),
    )
    assert record["decision"] == "promoted"
    assert record["trigger"]["passed"]
    assert record["gates"]["passed"]
    assert record["champion_version_after"] == "v1.1.0"
    assert Path(record["candidate_artifact"]).exists()
    assert Path(record["manifest_path"]).exists()
    # versioned manifest binds model + calibration
    manifest_payload = __import__("json").loads(Path(record["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest_payload["version"] == "v1.1.0"
    assert Path(manifest_payload["model_path"]).exists()
    assert Path(manifest_payload["calibration_path"]).exists()
    history = Path(retrain_cfg.get_nested("pipeline.history_path"))
    assert history.exists()


def test_retraining_blocks_when_no_drift_alert(tmp_path):
    data_cfg, retrain_cfg = _configs(tmp_path)
    manifest = {"engine_ids": {"validation": list(range(16, 26))}}
    record = run_retraining(
        "FDTEST",
        data_config=data_cfg,
        training_config=load_config("training"),
        retraining_config=retrain_cfg,
        prepared=_prepared(),
        manifest=manifest,
        drift_summary={"scenarios": {}},
        champion_model=_DummyModel(10),
        candidate_factory=lambda *args: _DummyModel(1),
    )
    assert record["decision"] == "blocked_by_trigger"
    assert record["action"] == "retained_champion"

def test_retraining_cooldown_fails_closed_on_malformed_history(tmp_path):
    data_cfg, retrain_cfg = _configs(tmp_path)
    manifest = {"engine_ids": {"validation": list(range(16, 26))}}
    # malformed timestamp should fail closed (block retraining)
    history = tmp_path / "registry" / "history.json"
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text('[{"subset":"FDTEST","created_at":"not-a-date"}]', encoding="utf-8")
    record = run_retraining(
        "FDTEST",
        data_config=data_cfg,
        training_config=load_config("training"),
        retraining_config=retrain_cfg,
        prepared=_prepared(),
        manifest=manifest,
        drift_summary={"scenarios": {"official_test_unshifted": {"drift": {"batch_drift_detected": True}}}},
        champion_model=_DummyModel(10),
        candidate_factory=lambda *args: _DummyModel(1),
    )
    assert record["decision"] == "blocked_by_trigger"
    assert record["trigger"]["cooldown_ok"] is False
