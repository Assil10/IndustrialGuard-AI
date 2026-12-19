"""Orchestrate drift-triggered champion/challenger retraining."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from ..config import PROJECT_ROOT, Config, load_config, resolve_path
from ..data.pipeline import load_prepared
from ..evaluation.metrics import regression_metrics
from ..logging_utils import get_logger
from ..models.registry import load_model
from ..models.sklearn_models import FlattenedSklearnModel, build_sklearn_estimator
from ..uncertainty.conformal import ConformalCalibrator, empirical_coverage
from ..utils.io import read_json, utc_now, write_json
from .gates import evaluate_gates
from .registry import ModelRegistry, load_manifest

logger = get_logger("industrialguard.retraining")


def select_validation_subgroups(
    manifest: dict, *, n_new_engines: int, seed: int
) -> dict[str, list[int]]:
    """Split validation engines into challenger-training and untouched gate sets."""
    ids = sorted(int(value) for value in manifest["engine_ids"]["validation"])
    if not ids:
        raise ValueError("Validation split contains no engines")
    count = min(max(1, int(n_new_engines)), max(1, len(ids) - 1))
    chosen = set(
        int(value)
        for value in np.random.default_rng(int(seed)).choice(ids, size=count, replace=False)
    )
    return {
        "new_labeled": sorted(chosen),
        "gate": [value for value in ids if value not in chosen],
    }


def run_retraining(
    subset: str,
    *,
    data_config: Config | None = None,
    training_config: Config | None = None,
    retraining_config: Config | None = None,
    approve: bool = False,
    prepared: dict | None = None,
    manifest: dict | None = None,
    drift_summary: dict | None = None,
    champion_model: Any | None = None,
    candidate_factory: Any | None = None,
) -> dict:
    """Run one retraining episode and return a JSON-serializable decision record.

    ``candidate_factory`` and ``champion_model`` are injectable for tests. In normal
    CLI use the champion is loaded from the registry and the challenger is retrained
    with the configured candidate model.
    """
    data_cfg = data_config or load_config("data")
    train_cfg = training_config or load_config("training")
    retrain_cfg = retraining_config or load_config("retraining")
    subset = subset.upper()
    experiment_dir = data_cfg.path("paths.artifacts_dir") / "experiments"

    if prepared is None:
        prepared = load_prepared(subset, data_config=data_cfg)
    if manifest is None:
        manifest = read_json(experiment_dir / f"{subset}_split_manifest.json")
    if drift_summary is None:
        drift_path = experiment_dir / f"{subset}_drift_report.json"
        drift_summary = read_json(drift_path) if drift_path.exists() else {}

    pipeline_cfg = retrain_cfg.get_nested("pipeline", {}) or {}
    trigger_cfg = retrain_cfg.get_nested("triggers", {}) or {}
    seed = int(pipeline_cfg.get("seed", 42))
    subgroups = select_validation_subgroups(
        manifest,
        n_new_engines=int(pipeline_cfg.get("new_labeled_engines", 5)),
        seed=seed,
    )

    val_meta = prepared["metadata"]["validation"]
    X_val = np.asarray(prepared["X_validation"])
    y_val = np.asarray(prepared["y_validation"])
    if len(val_meta) != len(X_val):
        raise ValueError("Validation metadata and window arrays are misaligned")
    new_mask = np.isin(val_meta["engine_id"].to_numpy(), subgroups["new_labeled"])
    gate_mask = np.isin(val_meta["engine_id"].to_numpy(), subgroups["gate"])

    X_new = X_val[new_mask]
    y_new = y_val[new_mask]
    X_gate = X_val[gate_mask]
    y_gate = y_val[gate_mask]
    n_gate_engines = int(val_meta.loc[gate_mask, "engine_id"].nunique())

    baseline = drift_summary.get("scenarios", {}).get("official_test_unshifted", {})
    drift_alert = bool(
        baseline.get("drift", {}).get("batch_drift_detected", False)
    )
    cooldown_ok = _cooldown_ok(retrain_cfg, subset)
    trigger = {
        "drift_alert": drift_alert,
        "require_drift_alert": bool(trigger_cfg.get("require_drift_alert", True)),
        "n_new_labeled_engines": int(len(subgroups["new_labeled"])),
        "n_new_labeled_rows": int(len(X_new)),
        "min_new_labeled_engines": int(trigger_cfg.get("min_new_labeled_engines", 5)),
        "min_new_labeled_rows": int(trigger_cfg.get("min_new_labeled_rows", 500)),
        "cooldown_ok": cooldown_ok,
    }
    trigger["passed"] = bool(
        (not trigger["require_drift_alert"] or drift_alert)
        and trigger["n_new_labeled_engines"] >= trigger["min_new_labeled_engines"]
        and trigger["n_new_labeled_rows"] >= trigger["min_new_labeled_rows"]
        and cooldown_ok
    )

    registry = ModelRegistry(resolve_path(retrain_cfg.get_nested("champion.registry_path", "artifacts/registry/models.json")))
    champion_entry = registry.champion(subset)
    if champion_entry is None:
        champion_entry = _initial_entry(subset, experiment_dir, retrain_cfg)
        registry.initialize(subset, champion_entry)
        champion_entry = registry.champion(subset)
    entry_before = dict(champion_entry)

    record: dict[str, Any] = {
        "subset": subset,
        "created_at": utc_now(),
        "champion_version_before": entry_before.get("version"),
        "subgroups": subgroups,
        "trigger": trigger,
        "n_gate_engines": n_gate_engines,
        "approval_requested": bool(approve),
    }

    if not trigger["passed"]:
        record.update(
            {
                "decision": "blocked_by_trigger",
                "action": "retained_champion",
                "note": "Drift alert, new labeled data, or cooldown requirement was not satisfied.",
            }
        )
        _persist(record, retrain_cfg, experiment_dir, subset)
        return record

    if champion_model is None:
        manifest_ref = entry_before.get("manifest_path")
        if manifest_ref:
            from ..models.registry import load_manifest as _load_manifest, load_manifest_model
            champion_model = load_manifest_model(_load_manifest(manifest_ref, subset=subset))
        else:
            champion_model = load_model(subset, entry_before["model"])
    if candidate_factory is None:
        candidate_factory = _default_candidate_factory(
            subset, train_cfg, retrain_cfg, pipeline_cfg
        )
    candidate = candidate_factory(
        np.asarray(prepared["X_train"]),
        np.asarray(prepared["y_train"]),
        X_new,
        y_new,
    )
    candidate_name = str(pipeline_cfg.get("candidate_model", "xgboost")).lower()
    artifact_dir = resolve_path(
        pipeline_cfg.get("candidate_artifact_dir", "models"), create=True
    )
    candidate_path = artifact_dir / f"{subset}_candidate.{_suffix(candidate_name)}"
    candidate.save(candidate_path)
    record["candidate_artifact"] = _relative(candidate_path)

    gate_prepared = {**prepared, "X_gate": X_gate, "y_gate": y_gate}
    champion_eval = _evaluate_with_coverage(
        champion_model, gate_prepared, entry_before.get("model", "champion")
    )
    challenger_eval = _evaluate_with_coverage(candidate, gate_prepared, candidate_name)

    gate_result = evaluate_gates(
        champion_eval["metrics"],
        challenger_eval["metrics"],
        champion_coverage=champion_eval["coverage"],
        challenger_coverage=challenger_eval["coverage"],
        n_gate_engines=n_gate_engines,
        config=retrain_cfg,
    )
    record.update(
        {
            "champion_evaluation": champion_eval,
            "challenger_evaluation": challenger_eval,
            "gates": gate_result,
        }
    )

    if not gate_result["passed"]:
        registry.record_failure(subset, {"trigger": trigger, "gates": gate_result})
        record.update(
            {
                "decision": "rejected",
                "action": "rollback_on_gate_failure"
                if bool(pipeline_cfg.get("rollback_on_gate_failure", True))
                else "retained_champion",
                "reason": gate_result["reason"],
            }
        )
    elif bool(pipeline_cfg.get("approval_required", True)) and not approve:
        record.update(
            {
                "decision": "pending_approval",
                "action": "retained_champion",
                "reason": "Validation gates passed; operator approval is required.",
            }
        )
    else:
        # Promote by publishing an immutable versioned manifest, then atomically
        # switching the registry pointer. Existing version artifacts are never overwritten.
        next_version = _next_version_for(registry, subset)
        bundle = _write_versioned_challenger(
            subset=subset,
            version=next_version,
            model_name=candidate_name,
            model=candidate,
            prepared=prepared,
            evaluation=challenger_eval,
            pipeline_cfg=pipeline_cfg,
        )
        promoted = registry.promote(
            subset,
            {
                "model": candidate_name,
                "version": next_version,
                "metrics": challenger_eval["metrics"],
                "validation_coverage_90": challenger_eval["coverage"],
                "model_path": bundle["model_path"],
                "manifest_path": bundle["manifest_path"],
                "calibration_artifacts": bundle["calibration_artifacts"],
                "candidate_artifact": _relative(candidate_path),
            },
        )
        record.update(
            {
                "decision": "promoted",
                "action": "promoted_challenger",
                "champion_version_after": promoted["version"],
                "manifest_path": promoted.get("manifest_path"),
                "reason": "Validation gates passed and promotion was approved.",
            }
        )
        _plot_comparison(
            champion_eval,
            challenger_eval,
            subset,
            resolve_path(pipeline_cfg.get("figures_dir", "reports/figures"), create=True),
        )

    _persist(record, retrain_cfg, experiment_dir, subset)
    logger.info(
        "%s retraining: %s (%s)", subset, record["decision"], gate_result["reason"]
    )
    return record


def _evaluate_with_coverage(model: Any, prepared: dict, name: str) -> dict:
    X_cal = np.asarray(prepared["X_calibration"])
    X_gate = np.asarray(prepared["X_gate"]) if "X_gate" in prepared else None
    if X_gate is None:
        raise ValueError("Prepared payload must contain 'X_gate'")
    y_gate = np.asarray(prepared["y_gate"])
    cal_pred = np.clip(model.predict(X_cal), 0.0, None)
    calibrator = ConformalCalibrator(coverage=0.90).fit(
        np.asarray(prepared["y_calibration"]), cal_pred
    )
    pred = np.clip(model.predict(X_gate), 0.0, None)
    lower, upper = calibrator.predict_interval(pred)
    return {
        "model": name,
        "metrics": regression_metrics(y_gate, pred),
        "coverage": empirical_coverage(y_gate, lower, upper),
        "calibration_quantile": calibrator.quantile,
        "calibrator": calibrator,
        "n_calibration": int(calibrator.n_calibration),
    }


def _default_candidate_factory(subset, train_cfg, retrain_cfg, pipeline_cfg):
    name = str(pipeline_cfg.get("candidate_model", "xgboost")).lower()
    seed = int(pipeline_cfg.get("candidate_seed", 202))

    def factory(X_train, y_train, X_new, y_new):
        params = dict(train_cfg.get_nested(f"models.{name}", {}) or {})
        params.pop("enabled", None)
        params["random_state"] = seed
        estimator = build_sklearn_estimator(name, params)
        X = np.concatenate([FlattenedSklearnModel._flatten(X_train), FlattenedSklearnModel._flatten(X_new)])
        y = np.concatenate([np.asarray(y_train), np.asarray(y_new)])
        model = FlattenedSklearnModel(name=name, params=params, estimator=estimator)
        model.fit(X, y)
        return model

    return factory


def _suffix(name: str) -> str:
    return "pt" if name.lower() in {"lstm", "gru"} else "joblib"


def _relative(path: str | Path) -> str:
    """Store project-relative artifact paths in committed JSON metadata."""
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(candidate)


def _initial_entry(subset: str, experiment_dir: Path, retrain_cfg: Config) -> dict:
    """Create an initial champion record.

    Uses validation metrics when available (never the official test set). If no
    trustworthy selection artifact exists, falls back to configured default model.
    The entry is a pointer candidate; callers should attach a versioned manifest.
    """
    comparison_path = experiment_dir / f"{subset}_all_models.json"
    if comparison_path.exists():
        payload = read_json(comparison_path)
        rows = []
        for name, value in (payload.get("models") or {}).items():
            metrics = value.get("validation_metrics") or value.get("val_metrics")
            if metrics:
                rows.append({"model": name, **metrics, "selection_split": "validation"})
        # Legacy fallback: older artifacts may only contain test metrics. Mark explicitly.
        if not rows:
            for name, value in (payload.get("models") or {}).items():
                metrics = value.get("test_metrics")
                if metrics:
                    rows.append({"model": name, **metrics, "selection_split": "test_legacy_unverified"})
        if rows:
            winner = min(rows, key=lambda row: (row.get("mae", 1e9), row.get("nasa_score", 1e9)))
            model_name = str(winner["model"])
            return {
                "model": model_name,
                "metrics": {k: winner.get(k) for k in ("mae", "rmse", "nasa_score", "bias", "r2", "n") if k in winner},
                "model_path": _relative(resolve_path("models") / f"{subset}_{model_name}.{_suffix(model_name)}"),
                "version": str(retrain_cfg.get_nested("champion.initial_version", "v1.0.0")),
                "source": "initial_validation_selection" if winner.get("selection_split") == "validation" else "initial_legacy_test_selection_unverified",
                "selection_split": winner.get("selection_split"),
            }
    return {
        "model": "xgboost",
        "metrics": {},
        "model_path": _relative(resolve_path("models") / f"{subset}_xgboost.joblib"),
        "version": str(retrain_cfg.get_nested("champion.initial_version", "v1.0.0")),
        "source": "default",
        "selection_split": "unknown",
    }


def _cooldown_ok(retrain_cfg: Config, subset: str) -> bool:
    """Return True only when retraining is allowed by cooldown policy.

    Malformed timestamps fail closed (return False) to avoid accidental rapid
    retraining when history is corrupted.
    """
    cooldown = int(retrain_cfg.get_nested("triggers.cooldown_hours", 24))
    if cooldown <= 0:
        return True
    history_path = resolve_path(retrain_cfg.get_nested("pipeline.history_path", "artifacts/registry/retraining_history.json"))
    if not history_path.exists():
        return True
    try:
        history = read_json(history_path)
    except Exception:
        logger.warning("Retraining history unreadable/corrupt; failing closed for cooldown: %s", history_path)
        return False
    if not isinstance(history, list):
        return False
    for record in reversed(history):
        if not isinstance(record, dict) or record.get("subset") != subset:
            continue
        ts = record.get("created_at")
        if not ts:
            logger.warning("Missing created_at in retraining history; failing closed for cooldown")
            return False
        try:
            created = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        except ValueError:
            logger.warning("Malformed created_at in retraining history; failing closed for cooldown: %r", ts)
            return False
        return datetime.now(timezone.utc) - created >= timedelta(hours=cooldown)
    return True


def _next_version_for(registry: ModelRegistry, subset: str) -> str:
    champion = registry.champion(subset)
    if not champion or not champion.get("version"):
        return "v1.1.0"
    from .registry import _next_version
    return _next_version(str(champion["version"]))


def _persist(record: dict, retrain_cfg: Config, experiment_dir: Path, subset: str) -> None:
    write_json(record, experiment_dir / f"{subset}_retraining.json")
    history_path = resolve_path(
        resolve_path(
            retrain_cfg.get_nested(
                "pipeline.history_path", "artifacts/registry/retraining_history.json"
            )
        )
    )
    history = read_json(history_path) if history_path.exists() else []
    if not isinstance(history, list):
        history = []
    history.append(record)
    if len(history) > 200:
        history = history[-200:]
    write_json(history, history_path)



def _write_versioned_challenger(
    *,
    subset: str,
    version: str,
    model_name: str,
    model: Any,
    prepared: dict,
    evaluation: dict,
    pipeline_cfg: dict,
) -> dict:
    """Persist an immutable version bundle for a challenger.

    The bundle contains the model binary, conformal calibration artifact(s), and a
    manifest that binds them to the same version and data contract.
    """
    root = resolve_path(pipeline_cfg.get("versions_dir", "artifacts/registry/versions"), create=True)
    vdir = root / subset.upper() / version
    vdir.mkdir(parents=True, exist_ok=False)

    model_path = vdir / f"{subset.upper()}_{model_name}_{version}.{_suffix(model_name)}"
    model.save(model_path)

    # Calibrate on the same calibration set used for evaluation; persist as versioned artifact.
    X_cal = np.asarray(prepared["X_calibration"])
    y_cal = np.asarray(prepared["y_calibration"])
    cal_pred = np.clip(model.predict(X_cal), 0.0, None)
    conformal_artifacts: dict[str, str] = {}
    for coverage in (0.90, 0.95):
        calibrator = ConformalCalibrator(coverage=coverage).fit(y_cal, cal_pred)
        key = f"{coverage:.2f}"
        payload = {
            "subset": subset,
            "model": model_name,
            "model_version": version,
            "created_at": utc_now(),
            "calibration_split": "engine_grouped_calibration_windows",
            "calibration": calibrator.to_dict(),
            "n_calibration_windows": int(calibrator.n_calibration),
        }
        path = vdir / f"conformal_{key}.json"
        write_json(payload, path)
        conformal_artifacts[key] = _relative(path)

    summary = prepared.get("summary") or read_json(resolve_path("artifacts/experiments") / f"{subset}_preprocessing.json")
    manifest = {
        "version": version,
        "subset": subset,
        "model_name": model_name,
        "model_path": _relative(model_path),
        "calibration_path": conformal_artifacts["0.90"],
        "conformal_artifacts": conformal_artifacts,
        "feature_columns": list(summary.get("feature_columns", [])),
        "sequence_length": int((summary.get("config") or {}).get("sequence_length") or prepared["X_calibration"].shape[1]),
        "n_features": int(summary.get("n_features") or prepared["X_calibration"].shape[2]),
        "scaler_path": _relative(summary.get("scaler_path")) if summary.get("scaler_path") else None,
        "created_at": utc_now(),
        "validation_gate_metrics": evaluation.get("metrics", {}),
        "validation_coverage_90": evaluation.get("coverage"),
        "notes": "Calibration computed from the promoted model on the engine-grouped calibration windows; same calibration unit as training-time conformal script.",
    }
    manifest_path = vdir / "manifest.json"
    write_json(manifest, manifest_path)
    return {
        "manifest_path": _relative(manifest_path),
        "model_path": _relative(model_path),
        "calibration_artifacts": conformal_artifacts,
        "version_dir": _relative(vdir),
    }

def _plot_comparison(champion: dict, challenger: dict, subset: str, figures_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = ("mae", "rmse", "nasa_score")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(
        ["champion", "challenger"],
        [champion["metrics"][key] for key in metrics[:2]],
        color=["#8b949e", "#3fb950"],
    )
    axes[0].set_title("Validation error")
    axes[1].bar(
        ["champion", "challenger"],
        [champion["coverage"], challenger["coverage"]],
        color=["#8b949e", "#2f81f7"],
    )
    axes[1].set_ylim(0, 1)
    axes[1].set_title("90% empirical coverage")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{subset} retraining gate comparison")
    fig.tight_layout()
    path = figures_dir / f"{subset.lower()}_retraining_gates.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
