"""Data,-split, and preprocessing provenance view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Data and splits",
        "Provenance for the C-MAPSS subset: raw cycle counts, grouped splits, window tensor shapes, and the leakage controls applied before training.",
        eyebrow=f"{subset} · provenance",
    )

    eda = data.load_eda(subset) or {}
    prep = data.load_preprocessing(subset) or {}
    manifest = data.load_split_manifest(subset) or {}

    if not eda and not prep:
        theme.empty_state(
            "No data or preprocessing artifact is available.",
            "python scripts/prepare_data.py --subset " + subset,
        )
        return

    if eda:
        theme.section("Raw dataset")
        cycles = eda.get("cycles", {}) or {}
        rul = eda.get("rul", {}) or {}
        theme.metric_grid(
            {
                "Train rows": (eda.get("n_rows") or {}).get("train"),
                "Test rows": (eda.get("n_rows") or {}).get("test"),
                "Train engines": (eda.get("n_engines") or {}).get("train"),
                "Test engines": (eda.get("n_engines") or {}).get("test"),
                "Missing values": eda.get("missing_values"),
                "RUL cap": eda.get("rul_cap"),
            },
            precision=0,
        )
        st.caption(
            f"Train cycles: {_range(cycles.get('train'))} · Test cycles: {_range(cycles.get('test'))} · "
            f"RUL mean {_fmt(rul.get('mean'))} · capped fraction {_fmt(rul.get('cap_fraction'))}"
        )

    left, right = st.columns(2)
    with left:
        theme.section("Sensor–RUL correlation")
        correlations = eda.get("sensor_rul_correlation", {}) or {}
        frame = _correlation_frame(correlations)
        theme.bar_chart(frame, category="sensor", value="correlation", color=theme.AMBER)
    with right:
        theme.section("Validation split")
        if manifest:
            n_engines = manifest.get("n_engines", {}) or {}
            n_rows = manifest.get("n_rows", {}) or {}
            split = pd.DataFrame(
                [
                    {
                        "split": name,
                        "engines": n_engines.get(name),
                        "rows": n_rows.get(name),
                    }
                    for name in ("train", "calibration", "validation")
                ]
            )
            theme.show_frame(split)
            st.caption(
                f"Strategy: {manifest.get('strategy', '—')} · seed {manifest.get('seed', '—')} · "
                f"validation fraction {_fmt(manifest.get('validation_fraction'))}"
            )
        else:
            theme.empty_state("No split manifest was found.")

    if prep:
        theme.section("Persistent windows")
        config = prep.get("config", {}) or {}
        theme.metric_grid(
            {
                "Features": prep.get("n_features"),
                "Sequence length": config.get("sequence_length"),
                "Stride": config.get("stride"),
                "RUL cap": config.get("rul_cap"),
            },
            precision=0,
        )
        shapes = prep.get("window_shapes", {}) or {}
        shape_frame = pd.DataFrame(
            [
                {
                    "split": name,
                    "windows": (payload.get("X") or [None])[0],
                    "sequence": (payload.get("X") or [None, None])[1],
                    "features": (payload.get("X") or [None, None, None])[2],
                }
                for name, payload in shapes.items()
            ]
        )
        theme.show_frame(shape_frame)
        st.caption(f"Feature columns: {', '.join(map(str, prep.get('feature_columns', [])))}")
        st.caption(f"Dropped constant sensors: {', '.join(map(str, prep.get('dropped_sensors', [])))}")

        theme.section("Leakage controls")
        for control in prep.get("leakage_controls", []) or []:
            st.markdown(f"- {control}")

    figures = [path for path in data.figures_for(subset) if "eda_" in path.name.lower()]
    if figures:
        theme.section("Exploratory figures")
        choice = st.selectbox(
            "Figure",
            options=[path.name for path in figures],
            label_visibility="collapsed",
        )
        selected = next(path for path in figures if path.name == choice)
        theme.show_figure(selected)


def _correlation_frame(values: dict) -> pd.DataFrame:
    rows = [
        {"sensor": name, "correlation": float(value)}
        for name, value in values.items()
        if value is not None and float(value) != 0.0
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["abs_correlation"] = frame["correlation"].abs()
    return frame.sort_values("abs_correlation", ascending=False).head(12).drop(columns="abs_correlation")


def _range(payload: dict | None) -> str:
    if not payload:
        return "—"
    return f"{_fmt(payload.get('min'))}–{_fmt(payload.get('max'))}"


def _fmt(value) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}" if isinstance(value, (int, float)) else str(value)
