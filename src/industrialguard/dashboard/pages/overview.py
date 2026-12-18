"""Mission control: one-screen posture for the selected subset."""

from __future__ import annotations

import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Mission control",
        "A research console for RUL prediction, calibrated uncertainty, drift, and controlled retraining. Every value below is read from a persisted experiment artifact.",
        eyebrow=f"{subset} · NASA C-MAPSS",
    )

    champion = data.load_registry().get("models", {}).get(subset, {}).get("champion", {})
    models = data.load_models(subset)
    conformal = data.load_conformal(subset)
    drift = data.load_drift_report(subset) or {}
    retraining = data.load_retraining(subset) or {}
    baseline_drift = (
        drift.get("scenarios", {})
        .get("official_test_unshifted", {})
        .get("drift", {})
        .get("batch_drift_detected")
    )
    coverage_90 = _coverage(conformal, 0.90)
    best_nasa = models["test_nasa_score"].min() if not models.empty else None

    theme.signal_strip(
        [
            ("Registered champion", f"{champion.get('model', '—')} {champion.get('version', '')}".strip(), "neutral"),
            ("Best test NASA score", best_nasa, "ok" if best_nasa is not None and best_nasa < 5 else "watch"),
            ("90% empirical coverage", coverage_90, "ok" if coverage_90 is not None and coverage_90 >= 0.90 else "warn"),
            ("Baseline drift alert", baseline_drift, "warn" if baseline_drift else "stable"),
            ("Last retraining", retraining.get("decision", "—"), _decision_state(retraining.get("decision"))),
        ]
    )
    theme.pills(
        [
            ("research simulation", "neutral"),
            ("engine-grouped evaluation", "stable"),
            ("local artifacts only", "neutral"),
        ]
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        theme.section("Model leaderboard", "Sorted by NASA score; lower is better.")
        theme.show_frame(
            models[
                [
                    "model",
                    "test_mae",
                    "test_rmse",
                    "test_nasa_score",
                    "val_mae",
                ]
            ].head(6)
            if not models.empty
            else models
        )
    with right:
        theme.section("Coverage at two levels")
        theme.show_frame(conformal[["coverage", "empirical_coverage", "mean_width"]])

    if retraining:
        theme.section("Last gate decision")
        champion_eval = retraining.get("champion_evaluation", {}) or {}
        challenger_eval = retraining.get("challenger_evaluation", {}) or {}
        comparison = st.dataframe(
            {
                "stage": ["champion", "challenger"],
                "mae": [
                    champion_eval.get("metrics", {}).get("mae"),
                    challenger_eval.get("metrics", {}).get("mae"),
                ],
                "nasa_score": [
                    champion_eval.get("metrics", {}).get("nasa_score"),
                    challenger_eval.get("metrics", {}).get("nasa_score"),
                ],
                "coverage_90": [
                    champion_eval.get("coverage"),
                    challenger_eval.get("coverage"),
                ],
            },
            use_container_width=True,
            hide_index=True,
        )
        del comparison
        theme.note(retraining.get("reason", "No reason was recorded for this episode."))
    else:
        theme.empty_state(
            "No retraining episode is available.",
            "python scripts/run_retraining.py --subset " + subset,
        )

    theme.note(
        "These are offline C-MAPSS experiments. Synthetic drift and simulated newly labeled engines are diagnostics, not evidence from a deployed industrial system."
    )


def _coverage(frame, target: float):
    if frame.empty:
        return None
    row = frame[frame["coverage"] == target]
    return float(row.iloc[0]["empirical_coverage"]) if not row.empty else None


def _decision_state(decision):
    return {
        "promoted": "ok",
        "pending_approval": "warn",
        "rejected": "critical",
        "blocked_by_trigger": "watch",
    }.get(decision, "neutral")
