"""Artifact-backed dashboard data loaders.

All dashboard views read persisted experiment JSON/CSV/PNG files. No metrics are
embedded in the UI code, and missing artifacts produce explicit empty states.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..config import PROJECT_ROOT

EXPERIMENT_DIR = PROJECT_ROOT / "artifacts" / "experiments"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"


def _relative(path: str | Path) -> str:
    """Make persisted absolute paths readable and machine-independent."""
    candidate = Path(path)
    try:
        return candidate.resolve().relative_to(PROJECT_ROOT).as_posix()
    except (ValueError, OSError):
        return str(candidate)


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


@st.cache_data(show_spinner=False)
def available_subsets() -> list[str]:
    """Return subsets with a persisted preprocessing summary."""
    return sorted(
        path.name.removesuffix("_preprocessing.json")
        for path in EXPERIMENT_DIR.glob("*_preprocessing.json")
    )


@st.cache_data(show_spinner=False)
def load_eda(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_eda.json")


@st.cache_data(show_spinner=False)
def load_preprocessing(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_preprocessing.json")


@st.cache_data(show_spinner=False)
def load_split_manifest(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_split_manifest.json")


@st.cache_data(show_spinner=False)
def load_models(subset: str) -> pd.DataFrame:
    """Combine available baseline/deep model artifacts into one leaderboard."""
    payload = _read_json(EXPERIMENT_DIR / f"{subset}_all_models.json")
    if payload is None:
        payload = _read_json(EXPERIMENT_DIR / f"{subset}_baseline_comparison.json")
    if payload is None:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for name, entry in payload.get("models", {}).items():
        if not isinstance(entry, dict):
            continue
        test = entry.get("test_metrics", {}) or {}
        validation = entry.get("validation_metrics", {}) or {}
        residuals = entry.get("residuals", {}) or {}
        history = entry.get("history", {}) or {}
        rows.append(
            {
                "model": name,
                "test_mae": _number(test.get("mae")),
                "test_rmse": _number(test.get("rmse")),
                "test_nasa_score": _number(test.get("nasa_score")),
                "test_bias": _number(test.get("bias")),
                "test_r2": _number(test.get("r2")),
                "val_mae": _number(validation.get("mae")),
                "val_nasa_score": _number(validation.get("nasa_score")),
                "residual_std": _number(residuals.get("std_error")),
                "late_fraction": _number(residuals.get("late_fraction")),
                "best_iteration": _number(history.get("best_iteration")),
                "test_engines": _number(entry.get("n_test_engines")),
                "artifact": _relative(entry.get("model_path", "")),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty and "test_nasa_score" in frame:
        frame = frame.sort_values("test_nasa_score").reset_index(drop=True)
    return frame


@st.cache_data(show_spinner=False)
def load_conformal(subset: str) -> pd.DataFrame:
    payload = _read_json(EXPERIMENT_DIR / f"{subset}_conformal.json")
    if payload is None:
        return pd.DataFrame()
    rows = []
    for key, entry in (payload.get("results") or {}).items():
        calibration = entry.get("calibration", {}) or {}
        test = entry.get("test", {}) or {}
        rows.append(
            {
                "coverage": _number(key),
                "nominal_coverage": _number(calibration.get("coverage")),
                "empirical_coverage": _number(test.get("empirical_coverage")),
                "mean_width": _number(test.get("mean_interval_width")),
                "median_width": _number(test.get("median_interval_width")),
                "calibration_quantile": _number(calibration.get("quantile")),
                "n_calibration": _number(calibration.get("n_calibration")),
                "n_test_engines": _number(test.get("n_test_engines")),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values("coverage").reset_index(drop=True)
    return frame


@st.cache_data(show_spinner=False)
def load_conformal_context(subset: str) -> dict:
    payload = _read_json(EXPERIMENT_DIR / f"{subset}_conformal.json") or {}
    results = payload.get("results") or {}
    return {
        "base_model": payload.get("base_model"),
        "assumptions": list(payload.get("assumptions", []) or []),
        "calibration_split": payload.get("calibration_split"),
        "test_split": payload.get("test_split"),
        "by_condition": {
            key: (entry.get("by_condition") or {})
            for key, entry in results.items()
            if isinstance(entry, dict) and entry.get("by_condition")
        },
    }


@st.cache_data(show_spinner=False)
def load_ensemble(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_ensemble_lstm.json")


@st.cache_data(show_spinner=False)
def load_drift_report(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_drift_report.json")


@st.cache_data(show_spinner=False)
def load_drift_scenarios(subset: str) -> pd.DataFrame:
    payload = load_drift_report(subset) or {}
    rows = []
    for name, entry in (payload.get("scenarios") or {}).items():
        if not isinstance(entry, dict):
            continue
        metrics = entry.get("metrics", {}) or {}
        conformal = entry.get("conformal", {}) or {}
        drift = entry.get("drift", {}) or {}
        rows.append(
            {
                "scenario": name,
                "mae": _number(metrics.get("mae")),
                "rmse": _number(metrics.get("rmse")),
                "nasa_score": _number(metrics.get("nasa_score")),
                "coverage_90": _number(conformal.get("empirical_coverage")),
                "mean_width": _number(conformal.get("mean_interval_width")),
                "drifted_features": _number(drift.get("n_drifted_features")),
                "drifted_fraction": _number(drift.get("drifted_fraction")),
                "max_psi": _number(drift.get("max_psi")),
                "batch_drift_detected": bool(drift.get("batch_drift_detected", False)),
            }
        )
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def load_drift_feature_tests(subset: str) -> pd.DataFrame:
    path = EXPERIMENT_DIR / f"{subset}_drift_feature_tests.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_retraining(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_retraining.json")


@st.cache_data(show_spinner=False)
def load_registry() -> dict:
    return _read_json(PROJECT_ROOT / "artifacts" / "registry" / "models.json") or {}


@st.cache_data(show_spinner=False)
def load_api_smoke(subset: str) -> dict | None:
    return _read_json(EXPERIMENT_DIR / f"{subset}_api_smoke.json")


@st.cache_data(show_spinner=False)
def artifact_inventory(subset: str) -> pd.DataFrame:
    """List committed experiment artifacts for one subset, newest first."""
    rows = []
    for path in sorted(EXPERIMENT_DIR.glob(f"{subset}_*")):
        if not path.is_file():
            continue
        stat = path.stat()
        rows.append(
            {
                "artifact": path.name,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified_utc": datetime.utcfromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        )
    return pd.DataFrame(rows).sort_values("modified_utc", ascending=False).reset_index(drop=True)


def figures_for(subset: str) -> list[Path]:
    """Return existing figures related to a subset."""
    token = subset.lower()
    return sorted(
        path
        for path in FIGURE_DIR.glob("*.png")
        if token in path.name.lower() and path.exists()
    )


def figure_path(subset: str, stem: str) -> Path | None:
    candidate = FIGURE_DIR / f"{subset.lower()}_{stem}.png"
    return candidate if candidate.exists() else None


def _number(value: Any) -> float | int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
