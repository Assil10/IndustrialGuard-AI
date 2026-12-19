"""Run split conformal prediction and optional deep-ensemble uncertainty analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config, resolve_path  # noqa: E402
from industrialguard.data.pipeline import load_prepared  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402
from industrialguard.models.registry import load_model  # noqa: E402
from industrialguard.uncertainty.conformal import (  # noqa: E402
    ConformalCalibrator,
    coverage_by_group,
    empirical_coverage,
    interval_width,
    operating_condition_groups,
)
from industrialguard.uncertainty.ensembles import DeepEnsemble  # noqa: E402
from industrialguard.utils.io import utc_now, write_dataframe, write_json  # noqa: E402
from industrialguard.retraining.registry import ModelRegistry  # noqa: E402

logger = setup_logging("industrialguard.uncertainty")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--model", default="xgboost")
    parser.add_argument("--coverages", nargs="+", type=float, default=[0.90, 0.95])
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--model-version", default=None, help="Version label to bind calibration artifacts to (defaults to champion registry version when available).")
    args = parser.parse_args()

    if args.model_version is None:
        champion = ModelRegistry().champion(args.subset.upper())
        if champion and str(champion.get("model", "")).lower() in {"xgb", "xgboost", args.model.lower()}:
            args.model_version = str(champion.get("version", "unknown"))
    else:
        args.model_version = str(args.model_version)

    data_cfg = load_config("data")
    unc_cfg = load_config("uncertainty")
    train_cfg = load_config("training")
    subset = args.subset.upper()
    prepared = load_prepared(subset, data_config=data_cfg)
    experiment_dir = data_cfg.path("paths.artifacts_dir") / "experiments"
    figures_dir = data_cfg.path("paths.artifacts_dir").parent / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(subset, args.model)
    cal_pred = np.clip(model.predict(prepared["X_calibration"]), 0.0, None)
    test_pred = np.clip(model.predict(prepared["X_test"]), 0.0, None)
    logger.info("Loaded %s for %s; calibration windows=%d", args.model, subset, len(cal_pred))

    test_meta = prepared["metadata"]["test"]
    cal_meta = prepared["metadata"]["calibration"]
    condition = operating_condition_groups(
        subset, test_meta["engine_id"], data_config=data_cfg
    )
    test_meta = test_meta.copy()
    test_meta["operating_condition_proxy"] = condition.reindex(test_meta["engine_id"]).to_numpy()

    results: dict[str, dict] = {}
    interval_frame = test_meta[["engine_id", "cycle", "target"]].copy()
    interval_frame["point_prediction"] = test_pred

    for coverage in args.coverages:
        calibrator = ConformalCalibrator(
            coverage=coverage,
            clip_lower_at_zero=bool(unc_cfg.get_nested("conformal.clip_lower_at_zero", True)),
        ).fit(prepared["y_calibration"], cal_pred)
        lower, upper = calibrator.predict_interval(test_pred)
        widths = interval_width(lower, upper)

        by_engine = coverage_by_group(
            prepared["y_test"], lower, upper, test_meta["engine_id"]
        )
        by_condition = coverage_by_group(
            prepared["y_test"], lower, upper, test_meta["operating_condition_proxy"]
        )
        write_dataframe(by_engine, experiment_dir / f"{subset}_coverage_by_engine_{coverage:.2f}.csv")
        write_dataframe(
            by_condition, experiment_dir / f"{subset}_coverage_by_condition_{coverage:.2f}.csv"
        )

        key = f"{coverage:.2f}"
        results[key] = {
            "calibration": calibrator.to_dict(),
            "test": {
                "nominal_coverage": float(coverage),
                "empirical_coverage": empirical_coverage(prepared["y_test"], lower, upper),
                "mean_interval_width": float(widths.mean()),
                "median_interval_width": float(np.median(widths)),
                "min_interval_width": float(widths.min()),
                "max_interval_width": float(widths.max()),
                "n_test_engines": int(len(test_pred)),
            },
            "by_condition": by_condition.to_dict(orient="records"),
        }
        interval_frame[f"lower_{key}"] = lower
        interval_frame[f"upper_{key}"] = upper
        logger.info(
            "Coverage %.0f%%: empirical %.3f, mean width %.2f cycles",
            coverage * 100,
            results[key]["test"]["empirical_coverage"],
            results[key]["test"]["mean_interval_width"],
        )

    write_dataframe(interval_frame, experiment_dir / f"{subset}_conformal_intervals.csv")

    payload = {
        "subset": subset,
        "base_model": args.model,
        "model_version": args.model_version,
        "created_at": utc_now(),
        "calibration_split": "engine_grouped_calibration_windows",
        "calibration_protocol_note": (
            "Calibration uses all windows from calibration-split engines (same as existing FD001 artifacts). "
            "This is leakage-safe by engine grouping but not exchangeable with one-final-window-per-engine test deployment; "
            "coverage is reported as an empirical diagnostic under this protocol."
        ),
        "test_split": "official NASA C-MAPSS test windows (last window per engine)",
        "results": results,
        "assumptions": [
            "Calibration and test residuals are exchangeable for marginal coverage under the stated calibration protocol.",
            "Coverage is marginal, not conditional on engine or operating condition.",
            "No coverage guarantee is claimed under arbitrary distribution shift.",
        ],
    }
    write_json(payload, experiment_dir / f"{subset}_conformal.json")

    # Also persist as a version-bound calibration artifact when a model version is known.
    if args.model_version:
        vdir = resolve_path("artifacts/registry/versions") / subset / str(args.model_version)
        vdir.mkdir(parents=True, exist_ok=True)
        for key, result in results.items():
            versioned = {
                "subset": subset,
                "model": args.model,
                "model_version": str(args.model_version),
                "created_at": utc_now(),
                "calibration_split": payload["calibration_split"],
                "calibration_protocol_note": payload["calibration_protocol_note"],
                "calibration": result["calibration"],
            }
            write_json(versioned, vdir / f"conformal_{key}.json")

    _plot_intervals(interval_frame, subset, args.coverages, figures_dir)
    _plot_coverage_width(results, subset, figures_dir)

    if args.ensemble:
        ensemble = DeepEnsemble(
            subset=subset,
            base_model="lstm",
            n_members=int(unc_cfg.get_nested("ensembles.n_members", 3)),
            seeds=list(unc_cfg.get_nested("ensembles.seeds", [101, 202, 303])),
            training_config=train_cfg,
        )
        summary = ensemble.fit(prepared)
        summary["comparison_to_conformal"] = {
            "mean_ensemble_dispersion": float(ensemble.test_std.mean()),
            "mean_conformal_width_90": results["0.90"]["test"]["mean_interval_width"]
            if "0.90" in results
            else None,
            "interpretation": "Dispersion is heuristic; conformal width has calibration semantics.",
        }
        ensemble.save()
        _save_dispersion_csv(
            test_meta["engine_id"].to_numpy(), ensemble.test_pred, ensemble.test_std,
            experiment_dir / f"{subset}_ensemble_dispersion.csv",
        )


def _plot_intervals(frame: pd.DataFrame, subset: str, coverages: list[float], figures_dir) -> None:
    if not coverages:
        return
    key = f"{coverages[-1]:.2f}"
    if f"lower_{key}" not in frame:
        return
    sample = frame.head(40)
    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(sample))
    ax.plot(x, sample["target"], "o", color="#f85149", label="True RUL", markersize=4)
    ax.plot(x, sample["point_prediction"], "o", color="#2f81f7", label="Predicted RUL", markersize=4)
    ax.vlines(
        x,
        sample[f"lower_{key}"],
        sample[f"upper_{key}"],
        color="#3fb950",
        alpha=0.6,
        linewidth=2,
        label=f"{key} conformal interval",
    )
    ax.set_xlabel("Test engine (first 40)")
    ax.set_ylabel("RUL (cycles)")
    ax.set_title(f"{subset} conformal prediction intervals")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures_dir / f"{subset.lower()}_conformal_intervals.png", dpi=140)
    plt.close(fig)


def _plot_coverage_width(results: dict, subset: str, figures_dir) -> None:
    coverages = [float(key) for key in results]
    empirical = [results[key]["test"]["empirical_coverage"] for key in results]
    widths = [results[key]["test"]["mean_interval_width"] for key in results]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    x = np.arange(len(coverages))
    ax1.bar(x - 0.18, empirical, width=0.36, color="#2f81f7", label="Empirical coverage")
    ax1.bar(x + 0.18, coverages, width=0.36, color="#8b949e", alpha=0.6, label="Nominal")
    ax1.set_ylabel("Coverage")
    ax1.set_xticks(x, [f"{value:.0%}" for value in coverages])
    ax2 = ax1.twinx()
    ax2.plot(x, widths, "o-", color="#3fb950", label="Mean width")
    ax2.set_ylabel("Mean width (cycles)")
    ax1.set_title(f"{subset} conformal coverage vs interval width")
    ax1.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figures_dir / f"{subset.lower()}_conformal_coverage.png", dpi=140)
    plt.close(fig)


def _save_dispersion_csv(engine_ids, mean, std, path) -> None:
    write_dataframe(
        pd.DataFrame({"engine_id": engine_ids, "ensemble_mean": mean, "ensemble_std": std}),
        path,
    )


if __name__ == "__main__":
    main()
