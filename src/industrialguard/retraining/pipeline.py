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
from .registry import ModelRegistry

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
        promoted_path = artifact_dir / f"{subset}_{candidate_name}.{_suffix(candidate_name)}"
        candidate.save(promoted_path)
        promoted = registry.promote(
            subset,
            {
                "model": candidate_name,
                "metrics": challenger_eval["metrics"],
                "validation_coverage_90": challenger_eval["coverage"],
                "model_path": _relative(promoted_path),
                "candidate_artifact": _relative(candidate_path),
            },
        )
        record.update(
            {
                "decision": "promoted",
                "action": "promoted_challenger",
                "champion_version_after": promoted["version"],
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
    }


def _default_candidate_factory(subset, train_cfg, retrain_cfg, pipeline_cfg):
    name = str(pipeline_cfg.get("candidate_model", "xgboost")).lower()
    seed = int(pipeline_cfg.get("candidate_seed", 202))

    def factory(X_train, y_train, X_new, y_new):
        params = dict(train_cfg.get_nested(f"models.{name}", {}) or {})
        params.pop("enabled", None)
        params.pop("early_stopping_rounds", None)
        params["random_state"] = seed
        if name in {"lstm", "gru"}:
            from ..models.torch_models import build_torch_model

            model = build_torch_model(
                name, params, input_size=X_train.shape[2]
            )
        else:
            model = FlattenedSklearnModel(build_sklearn_estimator(name, params), name=name)
        model.fit(np.concatenate([X_train, X_new]), np.concatenate([y_train, y_new]))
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


def _cooldown_ok(retrain_cfg: Config, subset: str) -> bool:
    hours = float((retrain_cfg.get_nested("triggers", {}) or {}).get("cooldown_hours", 24))
    registry = ModelRegistry(resolve_path(retrain_cfg.get_nested("champion.registry_path", "artifacts/registry/models.json")))
    entry = registry.champion(subset)
    if entry is None:
        return True
    stamp = entry.get("promoted_at") or entry.get("registered_at")
    if not stamp:
        return True
    try:
        promoted_at = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return True
    if promoted_at.tzinfo is None:
        promoted_at = promoted_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - promoted_at >= timedelta(hours=hours)


def _initial_entry(subset: str, experiment_dir: Path, retrain_cfg: Config) -> dict:
    comparison_path = experiment_dir / f"{subset}_all_models.json"
    model_name = "xgboost"
    metrics = None
    if comparison_path.exists():
        comparison = read_json(comparison_path)
        models = comparison.get("models", {})
        if models:
            model_name = min(models, key=lambda key: models[key]["test_metrics"]["nasa_score"])
            metrics = models[model_name]["test_metrics"]
    return {
        "model": model_name,
        "version": str(retrain_cfg.get_nested("champion.initial_version", "v1.0.0")),
        "metrics": metrics or {},
        "model_path": _relative(resolve_path("models") / f"{subset}_{model_name}.{_suffix(model_name)}"),
        "source": "baseline_comparison",
    }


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
