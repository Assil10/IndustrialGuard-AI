"""Split conformal intervals and the optional ensemble heuristic."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Uncertainty",
        "Split conformal intervals use a held-out engine-level calibration set. Coverage is marginal under exchangeability and is not guaranteed after distribution shift.",
        eyebrow=f"{subset} · uncertainty",
    )

    conformal = data.load_conformal(subset)
    context = data.load_conformal_context(subset)
    if conformal.empty:
        theme.empty_state(
            "No conformal calibration artifact is available.",
            "python scripts/run_uncertainty.py --subset " + subset + " --model xgboost --ensemble",
        )
        return

    theme.signal_strip(
        [
            ("Base model", context.get("base_model"), "neutral"),
            ("Calibration windows", conformal.iloc[0].get("n_calibration"), "neutral"),
            ("Levels", ", ".join(f"{float(v):.0%}" for v in conformal["coverage"]), "stable"),
            ("Lowest empirical coverage", conformal["empirical_coverage"].min(), "ok"),
        ]
    )

    theme.section("Calibrated intervals")
    theme.show_frame(
        conformal[
            [
                "coverage",
                "nominal_coverage",
                "empirical_coverage",
                "mean_width",
                "median_width",
                "calibration_quantile",
                "n_test_engines",
            ]
        ]
    )

    left, right = st.columns(2)
    with left:
        chart_frame = conformal.assign(level=conformal["coverage"].map(lambda value: f"{float(value):.0%}"))
        theme.bar_chart(
            chart_frame,
            category="level",
            value="empirical_coverage",
            title="Empirical coverage on official test",
            color=theme.TEAL,
        )
    with right:
        chart_frame = conformal.assign(level=conformal["coverage"].map(lambda value: f"{float(value):.0%}"))
        theme.bar_chart(
            chart_frame,
            category="level",
            value="mean_width",
            title="Mean interval width (cycles)",
            color=theme.AMBER,
        )

    theme.section("Calibration contract")
    st.caption(context.get("calibration_split") or "Calibration split metadata is unavailable.")
    st.caption(context.get("test_split") or "Test split metadata is unavailable.")
    for assumption in context.get("assumptions", []):
        st.markdown(f"- {assumption}")

    if context.get("by_condition"):
        theme.section("Condition-level diagnostics")
        st.json(context["by_condition"])

    figures = [path for path in data.figures_for(subset) if "conformal" in path.name.lower()]
    if figures:
        theme.section("Interval figures")
        choice = st.selectbox(
            "Figure",
            options=[path.name for path in figures],
            label_visibility="collapsed",
        )
        selected = next(path for path in figures if path.name == choice)
        theme.show_figure(selected)

    ensemble = data.load_ensemble(subset)
    if ensemble:
        theme.section("Deep ensemble dispersion")
        comparison = pd.DataFrame(
            [
                {
                    "quantity": "mean ensemble dispersion",
                    "value": ensemble.get("mean_test_dispersion"),
                },
                {
                    "quantity": "mean conformal width (90%)",
                    "value": (ensemble.get("comparison_to_conformal") or {}).get(
                        "mean_conformal_width_90"
                    ),
                },
            ]
        )
        theme.show_frame(comparison)
        theme.note(ensemble.get("note") or "Ensemble dispersion is a heuristic, not calibrated coverage.")
