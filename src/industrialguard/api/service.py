"""Application factory for the IndustrialGuard inference API."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException

from ..config import load_config
from ..data.pipeline import load_prepared
from ..logging_utils import get_logger
from ..models.registry import load_manifest_model, load_manifest
from ..monitoring.drift import DriftMonitor, summarize_windows
from ..retraining.registry import ModelRegistry, load_manifest as load_version_manifest
from ..uncertainty.conformal import ConformalCalibrator
from ..utils.io import read_json_if_exists, resolve_path
from .schemas import (
    DriftEvaluateRequest,
    IntervalResponse,
    PredictionRequest,
    PredictionResponse,
    WindowRequest,
)

logger = get_logger("industrialguard.api")


@dataclass
class APIContext:
    subset: str
    model: Any
    model_name: str
    model_version: str
    n_features: int
    sequence_length: int
    calibrators: dict[str, ConformalCalibrator]
    drift_monitor: DriftMonitor | None
    feature_names: list[str]
    manifest_path: str | None = None


def create_app() -> FastAPI:
    """Create the FastAPI application."""
    app = FastAPI(
        title="IndustrialGuard AI",
        description="Uncertainty-aware C-MAPSS RUL prediction and monitoring API",
        version="1.0.0",
    )

    @app.get("/", tags=["meta"])
    def root() -> dict:
        return {"service": "IndustrialGuard AI", "docs": "/docs", "health": "/health"}

    @app.get("/health", tags=["meta"])
    def health(subset: str = "FD001") -> dict:
        context = _context_or_503(subset)
        return {
            "status": "ok",
            "subset": context.subset,
            "model": context.model_name,
            "model_version": context.model_version,
            "n_features": context.n_features,
            "sequence_length": context.sequence_length,
            "conformal_levels": sorted(context.calibrators),
            "drift_monitor_available": context.drift_monitor is not None,
        }

    @app.get("/model/info", tags=["model"])
    def model_info(subset: str = "FD001") -> dict:
        context = _context_or_503(subset)
        champion = _champion(subset)
        return {
            "subset": context.subset,
            "model": context.model_name,
            "version": context.model_version,
            "manifest_path": context.manifest_path,
            "input_shape": [context.sequence_length, context.n_features],
            "validation_metrics": champion.get("metrics", {}),
            "validation_coverage_90": champion.get("validation_coverage_90"),
            "registered_at": champion.get("promoted_at") or champion.get("registered_at"),
        }

    @app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
    def predict(request: PredictionRequest) -> PredictionResponse:
        context = _context_or_503(request.subset)
        windows = _validate_windows(request.windows, context, "windows")
        return _build_prediction(context, windows, request.coverages, request.clip_nonnegative)

    @app.post("/predict/window", response_model=PredictionResponse, tags=["prediction"])
    def predict_window(request: WindowRequest) -> PredictionResponse:
        context = _context_or_503(request.subset)
        window = np.asarray([request.window], dtype="float32")
        windows = _validate_windows(window.tolist(), context, "window")
        return _build_prediction(context, windows, request.coverages, True)

    @app.get("/drift/status", tags=["monitoring"])
    def drift_status(subset: str = "FD001") -> dict:
        subset = subset.upper()
        report = read_json_if_exists(
            f"artifacts/experiments/{subset}_drift_report.json", {}
        )
        baseline = report.get("scenarios", {}).get("official_test_unshifted", {})
        return {
            "subset": subset,
            "available": bool(report),
            "baseline_drift": baseline.get("drift", {}),
            "adwin": report.get("adwin", {}),
            "scenarios": sorted(report.get("scenarios", {})),
        }

    @app.post("/drift/evaluate", tags=["monitoring"])
    def drift_evaluate(request: DriftEvaluateRequest) -> dict:
        context = _context_or_503(request.subset)
        if context.drift_monitor is None:
            raise HTTPException(status_code=503, detail="Drift reference is unavailable")
        windows = _validate_windows(request.windows, context, "windows")
        report = context.drift_monitor.evaluate(
            summarize_windows(windows), batch_name="api_batch"
        )
        features = report["features"].sort_values("psi", ascending=False).head(10)
        return {
            "subset": context.subset,
            "summary": report["summary"],
            "top_features": features.to_dict(orient="records"),
        }

    @app.get("/retraining/status", tags=["monitoring"])
    def retraining_status(subset: str = "FD001") -> dict:
        subset = subset.upper()
        record = read_json_if_exists(
            f"artifacts/experiments/{subset}_retraining.json", {}
        )
        champion = _champion(subset)
        return {
            "subset": subset,
            "champion_version": champion.get("version"),
            "champion_model": champion.get("model"),
            "last_decision": record.get("decision"),
            "last_action": record.get("action"),
            "last_reason": record.get("reason"),
            "created_at": record.get("created_at"),
        }

    return app


def _build_prediction(
    context: APIContext,
    windows: np.ndarray,
    coverages: list[float],
    clip: bool,
) -> PredictionResponse:
    prediction = np.asarray(context.model.predict(windows), dtype="float64").reshape(-1)
    if not np.isfinite(prediction).all():
        raise HTTPException(status_code=500, detail="Model produced non-finite predictions")
    if clip:
        prediction = np.clip(prediction, 0.0, None)

    intervals: dict[str, IntervalResponse] = {}
    seen: set[str] = set()
    for coverage in coverages:
        try:
            cov = float(coverage)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid coverage value: {coverage}") from exc
        if not (0.0 < cov < 1.0):
            raise HTTPException(status_code=400, detail=f"Coverage must be in (0,1): {coverage}")
        key = f"{cov:.2f}"
        if key in seen:
            continue
        seen.add(key)
        calibrator = context.calibrators.get(key)
        if calibrator is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported coverage {coverage}; available: {sorted(context.calibrators)}",
            )
        lower, upper = calibrator.predict_interval(prediction)
        intervals[key] = IntervalResponse(
            coverage=float(cov),
            lower=[float(value) for value in lower],
            upper=[float(value) for value in upper],
            calibration_quantile=float(calibrator.quantile),
            n_calibration=int(calibrator.n_calibration),
        )

    return PredictionResponse(
        subset=context.subset,
        model=context.model_name,
        model_version=context.model_version,
        n_samples=int(len(prediction)),
        sequence_length=int(windows.shape[1]),
        n_features=int(windows.shape[2]),
        predictions=[float(value) for value in prediction],
        intervals=intervals,
    )


def _validate_windows(raw: list, context: APIContext, field: str) -> np.ndarray:
    try:
        windows = np.asarray(raw, dtype="float32")
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"{field} must be numeric") from exc
    if windows.ndim != 3:
        raise HTTPException(
            status_code=400,
            detail=f"{field} must have shape [samples, sequence_length, features]",
        )
    if windows.shape[0] < 1:
        raise HTTPException(status_code=400, detail=f"{field} must contain at least one sample")
    if windows.shape[1] != context.sequence_length:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field} has {windows.shape[1]} timesteps; expected {context.sequence_length}. "
                "Input must match the versioned preprocessing contract."
            ),
        )
    if windows.shape[2] != context.n_features:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{field} has {windows.shape[2]} features; expected {context.n_features}. "
                "Feature order/count must match the model manifest."
            ),
        )
    if not np.isfinite(windows).all():
        bad = np.argwhere(~np.isfinite(windows))
        sample = bad[0].tolist() if len(bad) else []
        raise HTTPException(status_code=400, detail=f"{field} contains non-finite values at index {sample}")
    # Guard against absurd magnitudes that usually indicate unscaled/raw values.
    max_abs = float(np.max(np.abs(windows)))
    if max_abs > 1e6:
        raise HTTPException(status_code=400, detail=f"{field} contains extreme values (max_abs={max_abs:.3g}); check scaling/order")
    return windows


def _context_or_503(subset: str) -> APIContext:
    try:
        return _context(subset.upper())
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.error("API context unavailable for %s: %s", subset, exc)
        raise HTTPException(status_code=503, detail=f"Model context unavailable: {exc}") from exc


def _champion(subset: str) -> dict:
    registry = ModelRegistry(resolve_path(load_config("retraining").get_nested("champion.registry_path")))
    return registry.champion(subset) or {}


def _load_version_context(subset: str) -> tuple[dict, dict, dict[str, ConformalCalibrator], list[str], int, int]:
    """Load a versioned model+calibration bundle.

    Preferred path: champion entry -> manifest -> model + calibration artifact.
    Legacy fallback: champion model name + global conformal/preprocessing artifacts.
    The legacy fallback is explicit and only used when no manifest exists.
    """
    champion = _champion(subset)
    if not champion:
        raise FileNotFoundError(f"No registered champion for {subset}")

    manifest_ref = champion.get("manifest_path")
    if manifest_ref:
        manifest = load_version_manifest(resolve_path(manifest_ref), subset=subset)
        model = load_manifest_model(manifest)
        calibrators: dict[str, ConformalCalibrator] = {}
        for key, value in (manifest.get("conformal_artifacts") or {}).items():
            payload = read_json_if_exists(resolve_path(value), {})
            calibration = payload.get("calibration")
            if not calibration:
                raise ValueError(f"Calibration artifact missing payload: {value}")
            if str(payload.get("model_version", manifest["version"])) != str(manifest["version"]):
                raise ValueError(f"Calibration/model version mismatch for {value}")
            calibrators[str(key)] = ConformalCalibrator.from_dict(calibration)
        if not calibrators:
            # Single-artifact compatibility.
            payload = read_json_if_exists(resolve_path(manifest["calibration_path"]), {})
            calibration = payload.get("calibration")
            if not calibration:
                raise ValueError(f"Calibration artifact missing payload: {manifest['calibration_path']}")
            key = f"{float(calibration.get('coverage', 0.90)):.2f}"
            calibrators[key] = ConformalCalibrator.from_dict(calibration)
        feature_columns = [str(c) for c in manifest.get("feature_columns", [])]
        feature_names = [f"mean__{name}" for name in feature_columns] + [f"std__{name}" for name in feature_columns]
        return champion, manifest, calibrators, feature_names, int(manifest["sequence_length"]), int(manifest["n_features"])

    # Legacy fallback (pre-versioned registry). Kept for backward compatibility.
    model_name = str(champion["model"])
    model = load_model_from_legacy(subset, model_name)
    summary = read_json_if_exists(f"artifacts/experiments/{subset}_preprocessing.json", {})
    if not summary:
        raise FileNotFoundError(f"Preprocessing summary missing for {subset}")
    conformal = read_json_if_exists(f"artifacts/experiments/{subset}_conformal.json", {})
    calibrators = {
        key: ConformalCalibrator.from_dict(payload["calibration"])
        for key, payload in conformal.get("results", {}).items()
        if "calibration" in payload
    }
    if not calibrators:
        raise FileNotFoundError(f"No conformal calibration artifacts found for {subset}")
    feature_names = [f"mean__{name}" for name in summary["feature_columns"]] + [f"std__{name}" for name in summary["feature_columns"]]
    manifest = {
        "version": str(champion.get("version", "legacy")),
        "subset": subset,
        "model_name": model_name,
        "model_path": champion.get("model_path"),
        "calibration_path": f"artifacts/experiments/{subset}_conformal.json",
        "feature_columns": summary.get("feature_columns", []),
        "sequence_length": int(summary["config"]["sequence_length"]),
        "n_features": int(summary["n_features"]),
        "legacy_unversioned": True,
    }
    return champion, {"model": model, **manifest}, calibrators, feature_names, int(manifest["sequence_length"]), int(manifest["n_features"])


def load_model_from_legacy(subset: str, model_name: str):
    from ..models.registry import load_model
    return load_model(subset, model_name)


@lru_cache(maxsize=4)
def _context(subset: str) -> APIContext:
    subset = subset.upper()
    data_cfg = load_config("data")
    champion, manifest, calibrators, feature_names, sequence_length, n_features = _load_version_context(subset)
    model = manifest.pop("model") if "model" in manifest else load_manifest_model(manifest)
    model_name = str(manifest.get("model_name") or champion.get("model"))

    monitor: DriftMonitor | None = None
    try:
        prepared = load_prepared(subset, data_config=data_cfg)
        reference = summarize_windows(prepared["X_train"])
        monitor = DriftMonitor.from_config(load_config("monitoring")).fit_reference(reference, feature_names)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.warning("Drift reference unavailable for %s: %s", subset, exc)

    return APIContext(
        subset=subset,
        model=model,
        model_name=model_name,
        model_version=str(manifest.get("version", champion.get("version", "unknown"))),
        n_features=n_features,
        sequence_length=sequence_length,
        calibrators=calibrators,
        drift_monitor=monitor,
        feature_names=feature_names,
        manifest_path=str(champion.get("manifest_path")) if champion.get("manifest_path") else None,
    )
