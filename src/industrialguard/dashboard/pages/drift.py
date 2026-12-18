"""Drift watch: feature drift, synthetic shifts, and ADWIN error monitoring."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Drift watch",
        "Marginal feature drift is monitored against training-engine windows. Synthetic shifts are controlled diagnostics, not observations from a deployed machine.",
        eyebrow=f"{subset} · monitoring",
    )

    report = data.load_drift_report(subset) or {}
    scenarios = data.load_drift_scenarios(subset)
    if not report or scenarios.empty:
        theme.empty_state(
            "No drift report is available.",
            "python scripts/run_drift.py --subset " + subset + " --model xgboost",
        )
        return

    baseline = scenarios[scenarios["scenario"] == "official_test_unshifted"]
    adwin = report.get("adwin", {}) or {}
    if not baseline.empty:
        row = baseline.iloc[0]
        theme.signal_strip(
            [
                ("Baseline drift alert", bool(row.get("batch_drift_detected")), "warn" if row.get("batch_drift_detected") else "stable"),
                ("Drifted features", int(row.get("drifted_features") or 0), "warn"),
                ("Max PSI", row.get("max_psi"), "warn" if (row.get("max_psi") or 0) >= 0.2 else "stable"),
                ("ADWIN delay", adwin.get("detection_delay"), "watch" if adwin.get("detection_delay") is not None else "neutral"),
                ("Mean error change", adwin.get("relative_change"), "critical"),
            ]
        )

    theme.section("Scenario results")
    theme.show_frame(scenarios)

    left, right = st.columns(2)
    with left:
        theme.bar_chart(
            scenarios,
            category="scenario",
            value="nasa_score",
            title="NASA score by scenario (lower is better)",
            color=theme.RED,
        )
    with right:
        theme.bar_chart(
            scenarios,
            category="scenario",
            value="coverage_90",
            title="Empirical 90% coverage by scenario",
            color=theme.TEAL,
        )

    theme.section("Feature-level tests")
    tests = data.load_drift_feature_tests(subset)
    if not tests.empty:
        sort_column = "psi" if "psi" in tests.columns else None
        ordered = tests.sort_values(sort_column, ascending=False) if sort_column else tests
        theme.show_frame(ordered.head(20))
        st.caption("PSI thresholds are diagnostic; a marginal alert does not prove predictive degradation.")
    else:
        theme.empty_state("No per-feature CSV was persisted for this subset.")

    theme.section("Online error change")
    if adwin:
        theme.metric_grid(
            {
                "Observations": adwin.get("n_observations"),
                "Detections": adwin.get("n_detections"),
                "Transition": adwin.get("transition_index"),
                "First detection": adwin.get("first_detection_index"),
                "Delay": adwin.get("detection_delay"),
                "Delta": adwin.get("delta"),
            },
            precision=0,
        )
        st.caption(
            f"Mean absolute error {_fmt(adwin.get('mean_before'))} -> "
            f"{_fmt(adwin.get('mean_after'))} ({_fmt(adwin.get('relative_change'), percent=True)})."
        )
    else:
        theme.empty_state("No ADWIN result was persisted.")

    figures = [path for path in data.figures_for(subset) if "drift" in path.name.lower()]
    if figures:
        theme.section("Shift visualization")
        theme.show_figure(figures[0])

    theme.section("Interpretation")
    for statement in report.get("interpretation", []) or []:
        st.markdown(f"- {statement}")


def _fmt(value, *, percent: bool = False) -> str:
    if value is None:
        return "—"
    if percent:
        return f"{float(value):.1%}"
    return f"{float(value):.3f}"
