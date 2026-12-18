"""Service status, configuration snapshot, and reproduction surface."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ...config import load_config
from .. import data, theme

_ENDPOINTS = [
    ("GET", "/health", "Loaded model, version, input shape"),
    ("GET", "/model/info", "Champion metadata and validation metrics"),
    ("POST", "/predict", "Batch RUL predictions with conformal intervals"),
    ("POST", "/predict/window", "Single-window prediction"),
    ("GET", "/drift/status", "Persisted drift summary and ADWIN result"),
    ("POST", "/drift/evaluate", "Ad-hoc batch comparison to training reference"),
    ("GET", "/retraining/status", "Champion version and last decision"),
]


def render(subset: str) -> None:
    theme.page_intro(
        "Service and reproduction",
        "The local API surface, configuration snapshot, and persisted artifacts behind this dashboard. No authentication is enabled; the launcher binds to localhost by default.",
        eyebrow=f"{subset} · interface",
    )

    smoke = data.load_api_smoke(subset) or {}
    endpoints = smoke.get("endpoints", {}) or {}
    health = (endpoints.get("health") or {}).get("body", {}) or {}

    theme.signal_strip(
        [
            ("API smoke", "passed" if smoke else "not run", "ok" if smoke else "watch"),
            ("Service status", health.get("status"), "stable" if health.get("status") == "ok" else "warn"),
            ("Loaded model", health.get("model"), "neutral"),
            ("Version", health.get("model_version"), "neutral"),
            ("Input shape", _shape(health), "neutral"),
        ]
    )

    theme.section("Endpoints")
    smoke_keys = {
        "/health": "health",
        "/model/info": "model_info",
        "/predict": "predict",
        "/predict/window": "predict_window",
        "/drift/status": "drift_status",
        "/drift/evaluate": "drift_evaluate",
        "/retraining/status": "retraining_status",
    }
    endpoint_frame = pd.DataFrame(
        [
            {
                "method": method,
                "path": path,
                "purpose": purpose,
                "smoke_status": (endpoints.get(smoke_keys.get(path, "")) or {}).get(
                    "status_code"
                ),
            }
            for method, path, purpose in _ENDPOINTS
        ]
    )
    theme.show_frame(endpoint_frame)

    prediction_body = (endpoints.get("predict") or {}).get("body", {}) or {}
    predictions = prediction_body.get("predictions") or []
    if predictions:
        theme.section("Smoke-test predictions")
        prediction_frame = pd.DataFrame(
            {
                "sample": range(1, len(predictions) + 1),
                "predicted_rul": predictions,
            }
        )
        theme.bar_chart(
            prediction_frame,
            category="sample",
            value="predicted_rul",
            title="Predictions from real C-MAPSS test windows",
            color=theme.BLUE,
            horizontal=False,
        )
        intervals = prediction_body.get("intervals", {}) or {}
        if intervals:
            interval_frame = pd.DataFrame(
                [
                    {
                        "coverage": coverage,
                        "lower": payload.get("lower", [None])[0],
                        "upper": payload.get("upper", [None])[0],
                        "calibration_quantile": payload.get("calibration_quantile"),
                    }
                    for coverage, payload in intervals.items()
                ]
            )
            theme.show_frame(interval_frame)
    else:
        theme.empty_state(
            "No API smoke artifact is available.",
            "python scripts/smoke_api.py",
        )

    theme.section("Commands")
    theme.code_block(
        "\n".join(
            [
                "python scripts/serve_api.py --host 127.0.0.1 --port 8000",
                "python scripts/smoke_api.py",
                "python -m pytest -q",
                "streamlit run dashboard/app.py",
            ]
        )
    )

    theme.section("Configuration snapshot")
    config_tabs = st.tabs(["Data", "Training", "Uncertainty", "Monitoring", "Retraining"])
    for tab, name in zip(config_tabs, ["data", "training", "uncertainty", "monitoring", "retraining"]):
        with tab:
            st.json(dict(load_config(name)))

    theme.section("Persisted artifacts")
    theme.show_frame(data.artifact_inventory(subset))

    theme.note(
        "Restart the API and dashboard after promoting a new champion; both cache the loaded model context at startup."
    )


def _shape(health: dict) -> str:
    if health.get("sequence_length") is None or health.get("n_features") is None:
        return "—"
    return f"{health['sequence_length']} × {health['n_features']}"
