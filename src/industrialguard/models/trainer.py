"""Training and evaluation orchestration for baseline models."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import Config, load_config, resolve_path  # noqa: E402
from ..data.pipeline import load_prepared  # noqa: E402
from ..evaluation.metrics import (  # noqa: E402
    per_engine_metrics,
    regression_metrics,
    residual_summary,
)
from ..logging_utils import get_logger  # noqa: E402
from ..utils.io import utc_now, write_dataframe, write_json  # noqa: E402
from .sklearn_models import FlattenedSklearnModel, build_sklearn_estimator  # noqa: E402

logger = get_logger("industrialguard.models.trainer")

BASELINE_KEYS = {
    "rf": "random_forest",
    "random_forest": "random_forest",
    "xgb": "xgboost",
    "xgboost": "xgboost",
}


def train_baselines(
    subset: str,
    *,
    model_names: list[str] | None = None,
    training_config: Config | None = None,
    data_config: Config | None = None,
) -> dict:
    """Train configured tree baselines and persist evaluation artifacts."""
    train_cfg = training_config or load_config("training")
    data_cfg = data_config or load_config("data")
    subset = subset.upper()
    prepared = load_prepared(subset, data_config=data_cfg)
    metadata = prepared["metadata"]
    experiment_dir = resolve_path("artifacts/experiments", create=True)
    models_dir = resolve_path("models", create=True)
    figures_dir = resolve_path("reports/figures", create=True)

    names = [name.lower() for name in (model_names or ["rf", "xgb"])]
    results: dict[str, dict] = {}

    for name in names:
        key = BASELINE_KEYS.get(name)
        if key is None:
            raise ValueError(f"Unsupported baseline: {name}")
        if not bool(train_cfg.get_nested(f"models.{key}.enabled", True)):
            logger.info("Skipping disabled model %s", key)
            continue
        params = dict(train_cfg.get_nested(f"models.{key}", {}) or {})
        params.pop("enabled", None)

        logger.info("Training %s on %s", key, subset)
        model = FlattenedSklearnModel(build_sklearn_estimator(key, params), name=key)
        history = model.fit(
            prepared["X_train"],
            prepared["y_train"],
            X_val=prepared["X_validation"],
            y_val=prepared["y_validation"],
        )

        pred_val = np.clip(model.predict(prepared["X_validation"]), 0.0, None)
        pred_test = np.clip(model.predict(prepared["X_test"]), 0.0, None)
        metrics_val = regression_metrics(prepared["y_validation"], pred_val)
        metrics_test = regression_metrics(prepared["y_test"], pred_test)
        engine_metrics = per_engine_metrics(
            prepared["y_test"], pred_test, metadata["test"]["engine_id"]
        )

        model_path = models_dir / f"{subset}_{key}.joblib"
        model.save(model_path)

        predictions = metadata["test"][["engine_id", "cycle", "target"]].copy()
        predictions["prediction"] = pred_test
        predictions["error"] = pred_test - predictions["target"].to_numpy()
        write_dataframe(predictions, experiment_dir / f"{subset}_{key}_predictions.csv")
        write_dataframe(engine_metrics, experiment_dir / f"{subset}_{key}_per_engine.csv")

        record = {
            "model": key,
            "subset": subset,
            "created_at": utc_now(),
            "history": history,
            "validation_metrics": metrics_val,
            "test_metrics": metrics_test,
            "residuals": residual_summary(prepared["y_test"], pred_test),
            "model_path": str(model_path.resolve()),
            "n_test_engines": int(metadata["test"]["engine_id"].nunique()),
        }
        write_json(record, experiment_dir / f"{subset}_{key}_metrics.json")
        results[key] = record
        logger.info(
            "%s %s test MAE=%.3f RMSE=%.3f NASA=%.3f",
            subset,
            key,
            metrics_test["mae"],
            metrics_test["rmse"],
            metrics_test["nasa_score"],
        )

        _save_residual_plot(
            prepared["y_test"],
            pred_test,
            title=f"{subset} {key} test residuals",
            path=experiment_dir / f"{subset}_{key}_residuals.png",
        )

    comparison = {
        "subset": subset,
        "created_at": utc_now(),
        "models": results,
        "selection_metrics": ["mae", "rmse", "nasa_score"],
        "note": "All metrics are computed on official test engines with capped RUL labels.",
    }
    write_json(comparison, experiment_dir / f"{subset}_baseline_comparison.json")
    if results:
        _save_comparison_plot(results, subset, figures_dir / f"{subset.lower()}_baseline_comparison.png")
    return comparison


def _save_residual_plot(y_true: np.ndarray, y_pred: np.ndarray, *, title: str, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_true, y_pred, s=10, alpha=0.5, color="#2f81f7")
    limits = [float(min(y_true.min(), y_pred.min())), float(max(y_true.max(), y_pred.max()))]
    axes[0].plot(limits, limits, color="#f85149", linewidth=1, linestyle="--")
    axes[0].set_xlabel("True RUL")
    axes[0].set_ylabel("Predicted RUL")
    axes[0].set_title(title)
    axes[1].hist(y_pred - y_true, bins=30, color="#3fb950", edgecolor="#0b1a33")
    axes[1].set_xlabel("Prediction error (pred − true)")
    axes[1].set_title("Error distribution")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _save_comparison_plot(results: dict, subset: str, path) -> None:
    names = list(results)
    metrics = ("mae", "rmse", "nasa_score")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric in zip(axes, metrics):
        values = [results[name]["test_metrics"][metric] for name in names]
        ax.bar(names, values, color=["#2f81f7", "#3fb950", "#d29922", "#bc8cff"][: len(names)])
        ax.set_title(metric.upper())
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(f"{subset} baseline comparison — official test engines")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
