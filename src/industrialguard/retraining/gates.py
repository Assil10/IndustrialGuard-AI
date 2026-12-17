"""Validation gates that control challenger promotion."""

from __future__ import annotations

from typing import Any


def _ratio(challenger: float, champion: float) -> float:
    if champion == 0:
        return 0.0 if challenger == 0 else float("inf")
    return float(challenger / champion - 1.0)


def evaluate_gates(
    champion_metrics: dict[str, Any],
    challenger_metrics: dict[str, Any],
    *,
    champion_coverage: float,
    challenger_coverage: float,
    n_gate_engines: int,
    config,
) -> dict:
    """Decide whether a challenger may be promoted.

    Metrics are computed on validation engines that were not used to fit either the
    champion or the challenger. Gates test non-inferiority on error metrics, a minimum
    conformal coverage on the gate set, and a minimum number of evaluation engines.
    """
    gates_cfg = config.get_nested("validation_gates", {}) or {}
    pipeline_cfg = config.get_nested("pipeline", {}) or {}
    max_mae = float(gates_cfg.get("max_mae_increase", 0.05))
    max_rmse = float(gates_cfg.get("max_rmse_increase", 0.05))
    max_nasa = float(gates_cfg.get("max_nasa_score_increase", 0.10))
    min_coverage = float(gates_cfg.get("min_empirical_coverage_90", 0.85))
    min_engines = int(gates_cfg.get("min_eval_engines", 5))
    require_uncertainty = bool(gates_cfg.get("require_uncertainty_check", True))
    require_improvement = bool(pipeline_cfg.get("require_primary_improvement", True))

    changes = {
        "mae": _ratio(challenger_metrics["mae"], champion_metrics["mae"]),
        "rmse": _ratio(challenger_metrics["rmse"], champion_metrics["rmse"]),
        "nasa_score": _ratio(
            challenger_metrics["nasa_score"], champion_metrics["nasa_score"]
        ),
    }
    gates = {
        "mae_non_inferior": {
            "passed": bool(changes["mae"] <= max_mae),
            "relative_change": changes["mae"],
            "limit": max_mae,
        },
        "rmse_non_inferior": {
            "passed": bool(changes["rmse"] <= max_rmse),
            "relative_change": changes["rmse"],
            "limit": max_rmse,
        },
        "nasa_score_non_inferior": {
            "passed": bool(changes["nasa_score"] <= max_nasa),
            "relative_change": changes["nasa_score"],
            "limit": max_nasa,
        },
        "min_eval_engines": {
            "passed": bool(n_gate_engines >= min_engines),
            "n_gate_engines": int(n_gate_engines),
            "minimum": min_engines,
        },
    }
    if require_uncertainty:
        gates["empirical_coverage_90"] = {
            "passed": bool(challenger_coverage >= min_coverage),
            "challenger_coverage": float(challenger_coverage),
            "champion_coverage": float(champion_coverage),
            "minimum": min_coverage,
        }
    if require_improvement:
        improved = bool(
            challenger_metrics["mae"] < champion_metrics["mae"]
            or challenger_metrics["nasa_score"] < champion_metrics["nasa_score"]
        )
        gates["primary_improvement"] = {
            "passed": improved,
            "mae_change": changes["mae"],
            "nasa_score_change": changes["nasa_score"],
        }

    failed = [name for name, payload in gates.items() if not payload["passed"]]
    return {
        "passed": not failed,
        "gates": gates,
        "failed_gates": failed,
        "relative_changes": changes,
        "reason": "all validation gates passed" if not failed else f"failed gates: {', '.join(failed)}",
    }
