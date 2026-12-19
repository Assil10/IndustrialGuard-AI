"""Run feature-drift diagnostics and controlled shift simulations."""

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
from industrialguard.monitoring.drift import DriftMonitor, summarize_windows  # noqa: E402
from industrialguard.monitoring.simulation import (  # noqa: E402
    apply_shift,
    run_adwin_on_errors,
    simulate_scenarios,
)
from industrialguard.retraining.registry import ModelRegistry, load_manifest  # noqa: E402
from industrialguard.uncertainty.conformal import ConformalCalibrator  # noqa: E402
from industrialguard.utils.io import read_json, utc_now, write_dataframe, write_json  # noqa: E402

logger = setup_logging("industrialguard.drift")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--model", default="xgboost")
    parser.add_argument("--nominal-coverage", type=float, default=0.90)
    args = parser.parse_args()

    data_cfg = load_config("data")
    subset = args.subset.upper()
    experiment_dir = data_cfg.path("paths.artifacts_dir") / "experiments"
    figures_dir = data_cfg.path("paths.artifacts_dir").parent / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    prepared = load_prepared(subset, data_config=data_cfg)
    columns = prepared["summary"]["feature_columns"]
    names = [f"mean__{column}" for column in columns] + [f"std__{column}" for column in columns]

    reference = summarize_windows(prepared["X_train"])
    current = summarize_windows(prepared["X_test"])
    mon_cfg = load_config("monitoring")
    monitor = DriftMonitor.from_config(mon_cfg).fit_reference(reference, feature_names=names)
    baseline = monitor.evaluate(current, batch_name="official_test_unshifted")

    model = load_model(subset, args.model)
    key = f"{args.nominal_coverage:.2f}"
    champion = ModelRegistry(resolve_path("artifacts/registry/models.json")).champion(subset) or {}
    manifest_ref = champion.get("manifest_path")
    if manifest_ref:
        manifest = load_manifest(resolve_path(manifest_ref), subset=subset)
        artifact_ref = (manifest.get("conformal_artifacts") or {}).get(key) or manifest.get("calibration_path")
        calibration_payload = read_json(resolve_path(artifact_ref))
        calibration = calibration_payload.get("calibration")
        if not calibration:
            raise ValueError(f"Conformal artifact has no calibration payload: {artifact_ref}")
        if str(calibration_payload.get("model_version", manifest["version"])) != str(manifest["version"]):
            raise ValueError(f"Calibration/model version mismatch for {artifact_ref}")
        calibration_source = str(artifact_ref)
    else:
        calibration_payload = read_json(experiment_dir / f"{subset}_conformal.json")
        calibration = calibration_payload["results"][key]["calibration"]
        calibration_source = f"artifacts/experiments/{subset}_conformal.json (legacy, unversioned)"
    calibrator = ConformalCalibrator.from_dict(calibration)

    scenarios, feature_rows = simulate_scenarios(
        clean_windows=prepared["X_test"],
        y_true=prepared["y_test"],
        model=model,
        calibrator=calibrator,
        monitor=monitor,
        scenarios=tuple(mon_cfg.get_nested("simulation.scenarios", ["gaussian_noise", "mean_shift", "sensor_scale", "sensor_dropout", "mixed"])),
        severities=tuple(mon_cfg.get_nested("simulation.severities", ["mild", "moderate", "severe"])),
        seed=int(mon_cfg.get_nested("simulation.seed", 42)),
    )

    # Online error-based change detection: a stationary in-distribution error segment
    # (clean official test engines) followed by the same engines under severe shift.
    # ADWIN sees only scalar errors, not true labels or the known transition index.
    clean_errors = np.abs(
        np.clip(model.predict(prepared["X_test"]), 0.0, None) - prepared["y_test"]
    )
    shifted_test = apply_shift(
        prepared["X_test"], scenario="mixed", severity="severe", rng=np.random.default_rng(42)
    )
    shifted_errors = np.abs(
        np.clip(model.predict(shifted_test), 0.0, None) - prepared["y_test"]
    )
    adwin = run_adwin_on_errors(
        np.concatenate([clean_errors, shifted_errors]),
        transition_index=int(len(clean_errors)),
    )

    scenarios["official_test_unshifted"] = {
        "metrics": scenarios["baseline_unshifted_test"]["metrics"],
        "conformal": scenarios["baseline_unshifted_test"]["conformal"],
        "drift": baseline["summary"],
        "features": baseline["features"],
    }
    scenarios.pop("baseline_unshifted_test", None)

    scenario_rows: list[dict] = []
    for name, record in scenarios.items():
        scenario_rows.append(
            {
                "scenario": name,
                "mae": record["metrics"]["mae"],
                "rmse": record["metrics"]["rmse"],
                "nasa_score": record["metrics"]["nasa_score"],
                "coverage": record["conformal"]["empirical_coverage"],
                "max_psi": record["drift"]["max_psi"],
                "n_drifted_features": record["drift"].get("n_drifted_features", record["drift"].get("n_flagged")),
                "mean_standardized_shift": record["drift"]["mean_standardized_shift"],
            }
        )
    scenario_frame = pd.DataFrame(scenario_rows)
    write_dataframe(scenario_frame, experiment_dir / f"{subset}_drift_scenarios.csv")
    write_dataframe(
        pd.DataFrame(feature_rows), experiment_dir / f"{subset}_drift_feature_tests.csv"
    )

    serializable = {}
    for name, record in scenarios.items():
        serializable[name] = {
            "metrics": record["metrics"],
            "conformal": record["conformal"],
            "drift": record["drift"],
        }
    payload = {
        "subset": subset,
        "base_model": args.model,
        "model_version": str(champion.get("version", "legacy")),
        "calibration_source": calibration_source,
        "created_at": utc_now(),
        "reference": "training-engine windows only",
        "monitored": "official test windows plus controlled synthetic shifts",
        "nominal_coverage": float(args.nominal_coverage),
        "scenarios": serializable,
        "adwin": adwin,
        "interpretation": [
            "Feature drift is marginal and does not prove predictive degradation.",
            "Synthetic shifts are diagnostics, not observations from a real industrial system.",
            "ADWIN monitors absolute errors only; it is not a feature-drift test.",
        ],
    }
    write_json(payload, experiment_dir / f"{subset}_drift_report.json")

    _plot_scenarios(scenario_frame, subset, figures_dir)
    logger.info(
        "Baseline: %d/%d features drifted, max PSI=%.3f, coverage=%.3f",
        baseline["summary"]["n_drifted_features"],
        baseline["summary"]["n_features"],
        baseline["summary"]["max_psi"],
        scenarios["official_test_unshifted"]["conformal"]["empirical_coverage"],
    )
    logger.info("ADWIN detections: %d", adwin["n_detections"])


def _plot_scenarios(frame: pd.DataFrame, subset: str, figures_dir) -> None:
    plot = frame.dropna(subset=["max_psi"]).copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(plot["scenario"], plot["max_psi"], color="#d29922")
    axes[0].set_ylabel("Max PSI")
    axes[0].set_title("Worst per-feature distribution shift")
    axes[0].tick_params(axis="x", rotation=45)
    axes[1].plot(plot["scenario"], plot["mae"], "o-", color="#f85149", label="MAE")
    axes[1].plot(plot["scenario"], plot["coverage"], "o-", color="#3fb950", label="Coverage")
    axes[1].set_ylabel("MAE (cycles) / coverage")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(f"{subset} drift simulation")
    fig.tight_layout()
    fig.savefig(figures_dir / f"{subset.lower()}_drift_scenarios.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
