"""Seven-page Streamlit dashboard entrypoint.

Run with: ``streamlit run dashboard/app.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st  # noqa: E402

from industrialguard.dashboard import data, theme  # noqa: E402
from industrialguard.dashboard.pages import (  # noqa: E402
    data_splits,
    drift,
    models,
    overview,
    retraining,
    service,
    uncertainty,
)

theme.configure_page("Mission control")
theme.inject_theme()

with st.sidebar:
    st.markdown("## IndustrialGuard AI")
    st.caption("Uncertainty-aware predictive maintenance")
    st.markdown("---")
    subsets = data.available_subsets()
    selected = st.selectbox(
        "C-MAPSS subset",
        options=subsets or ["—"],
        key="industrialguard_subset",
    )
    st.caption("Every figure and number comes from a persisted experiment artifact.")


def mission_control() -> None:
    overview.render(selected)


def data_provenance() -> None:
    data_splits.render(selected)


def model_performance() -> None:
    models.render(selected)


def uncertainty_page() -> None:
    uncertainty.render(selected)


def drift_watch() -> None:
    drift.render(selected)


def retraining_page() -> None:
    retraining.render(selected)


def service_page() -> None:
    service.render(selected)


pages = [
    st.Page(mission_control, title="Mission control"),
    st.Page(data_provenance, title="Data and splits"),
    st.Page(model_performance, title="Models"),
    st.Page(uncertainty_page, title="Uncertainty"),
    st.Page(drift_watch, title="Drift watch"),
    st.Page(retraining_page, title="Retraining"),
    st.Page(service_page, title="Service and reproduction"),
]

st.navigation(pages, position="sidebar", expanded=False).run()
