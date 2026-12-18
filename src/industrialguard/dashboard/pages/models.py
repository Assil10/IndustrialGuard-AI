"""RUL model leaderboard and per-model diagnostics."""

from __future__ import annotations

import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Model leaderboard",
        "Official C-MAPSS test results for every trained candidate. NASA score and MAE are shown together because low mean error alone can hide late predictions.",
        eyebrow=f"{subset} · prediction",
    )

    frame = data.load_models(subset)
    if frame.empty:
        theme.empty_state(
            "No model comparison artifact is available.",
            "python scripts/train_models.py --subset " + subset + " --models rf xgb lstm gru",
        )
        return

    best = frame.iloc[0]
    theme.signal_strip(
        [
            ("Best NASA score", best.get("test_nasa_score"), "ok"),
            ("Best model", best.get("model"), "neutral"),
            ("Its test MAE", best.get("test_mae"), "stable"),
            ("Its validation MAE", best.get("val_mae"), "watch"),
            ("Test engines", best.get("test_engines"), "neutral"),
        ]
    )

    table_columns = [
        "model",
        "test_mae",
        "test_rmse",
        "test_nasa_score",
        "test_bias",
        "test_r2",
        "val_mae",
    ]
    theme.section("All candidates")
    theme.show_frame(frame[table_columns])

    left, right = st.columns(2)
    with left:
        theme.bar_chart(
            frame,
            category="model",
            value="test_nasa_score",
            title="NASA score (lower is better)",
            color=theme.AMBER,
        )
    with right:
        theme.bar_chart(
            frame,
            category="model",
            value="test_mae",
            title="Test MAE (cycles, lower is better)",
            color=theme.BLUE,
        )

    theme.section("Inspect one model")
    choice = st.selectbox("Model", options=frame["model"].tolist())
    row = frame[frame["model"] == choice].iloc[0]
    theme.metric_grid(
        {
            "Test MAE": row.get("test_mae"),
            "Test RMSE": row.get("test_rmse"),
            "NASA score": row.get("test_nasa_score"),
            "Bias": row.get("test_bias"),
            "Residual std": row.get("residual_std"),
            "Late fraction": row.get("late_fraction"),
        }
    )
    st.caption(
        f"Validation MAE {_fmt(row.get('val_mae'))} · validation NASA {_fmt(row.get('val_nasa_score'))} · "
        f"artifact {row.get('artifact', '—')}"
    )

    figures = [
        path
        for path in data.figures_for(subset)
        if "comparison" in path.name.lower()
    ]
    if figures:
        theme.section("Generated comparison")
        theme.show_figure(figures[0])

    theme.note(
        "The official test split is evaluation-only. Test engines never influence scaling, windowing, model fitting, or conformal calibration."
    )


def _fmt(value) -> str:
    return "—" if value is None else f"{value:.3f}"
