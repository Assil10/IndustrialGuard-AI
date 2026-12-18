"""Shared Streamlit presentation primitives for IndustrialGuard AI."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

INK = "#e8eff4"
MUTED = "#9fb2c0"
BASE = "#101820"
PANEL = "#18222c"
LINE = "#2b3a47"
AMBER = "#f0ac43"
TEAL = "#38bfa7"
RED = "#e46a68"
BLUE = "#6aa9db"

_STATE_COLOR = {
    "ok": TEAL,
    "stable": TEAL,
    "warn": AMBER,
    "watch": AMBER,
    "critical": RED,
    "bad": RED,
    "neutral": BLUE,
}

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

:root {
  --ig-ink: #e8eff4;
  --ig-muted: #9fb2c0;
  --ig-base: #101820;
  --ig-panel: #18222c;
  --ig-line: #2b3a47;
  --ig-amber: #f0ac43;
  --ig-teal: #38bfa7;
  --ig-red: #e46a68;
}

html, body, [class*="css"] {
  font-family: "IBM Plex Sans", "Segoe UI", sans-serif;
  color: var(--ig-ink);
}
[data-testid="stAppViewContainer"] { background: var(--ig-base); }
[data-testid="stSidebar"] {
  background: #131d26;
  border-right: 1px solid var(--ig-line);
}
[data-testid="stHeader"] { background: rgba(16, 24, 32, 0.85); }
.block-container { padding: 2.2rem 3.2rem 4rem; max-width: 1500px; }

h1 { font-size: 2.05rem; line-height: 1.15; font-weight: 600; letter-spacing: -0.02em; }
h2 { font-size: 1.12rem; font-weight: 600; letter-spacing: -0.01em; margin-top: 1.6rem; }
h3 { font-size: 0.96rem; font-weight: 600; }
p, li { color: var(--ig-muted); line-height: 1.55; max-width: 78ch; }
a { color: var(--ig-amber); }

.stButton > button, [data-testid="stSelectbox"] > div {
  border-color: var(--ig-line) !important;
}
[data-testid="stMetricValue"] {
  font-family: "IBM Plex Mono", monospace;
  font-size: 1.45rem !important;
  color: var(--ig-ink);
}
[data-testid="stMetricLabel"] { color: var(--ig-muted); }
[data-testid="stDataFrame"] { border: 1px solid var(--ig-line); border-radius: 8px; overflow: hidden; }
hr { border-color: var(--ig-line); }

.ig-title p { font-size: 0.95rem; margin-top: 0.35rem; }
.ig-eyebrow {
  color: var(--ig-amber);
  font-size: 0.82rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  margin-bottom: 0.35rem;
}
.ig-section-note { color: var(--ig-muted); font-size: 0.88rem; margin-top: -0.55rem; }
.ig-signal-row { display: flex; gap: 0.7rem; flex-wrap: wrap; margin: 1.1rem 0 0.4rem; }
.ig-signal {
  flex: 1 1 200px;
  min-width: 190px;
  background: var(--ig-panel);
  border: 1px solid var(--ig-line);
  border-left: 3px solid var(--ig-line);
  border-radius: 6px;
  padding: 0.75rem 0.9rem;
}
.ig-signal-label { color: var(--ig-muted); font-size: 0.78rem; }
.ig-signal-value {
  font-family: "IBM Plex Mono", monospace;
  font-size: 1.05rem;
  margin-top: 0.2rem;
  color: var(--ig-ink);
  word-break: break-word;
}
.ig-pill {
  display: inline-block;
  border: 1px solid currentColor;
  border-radius: 999px;
  padding: 0.12rem 0.55rem;
  font-size: 0.76rem;
  font-weight: 600;
  margin-right: 0.35rem;
}
.ig-note {
  background: var(--ig-panel);
  border-left: 3px solid var(--ig-amber);
  border-radius: 4px;
  padding: 0.8rem 1rem;
  color: var(--ig-muted);
  margin: 0.8rem 0;
}
.ig-empty {
  background: var(--ig-panel);
  border: 1px dashed var(--ig-line);
  border-radius: 6px;
  padding: 1.4rem;
  color: var(--ig-muted);
  margin: 0.9rem 0;
}
.ig-code {
  font-family: "IBM Plex Mono", monospace;
  background: var(--ig-panel);
  border: 1px solid var(--ig-line);
  border-radius: 6px;
  padding: 0.8rem 1rem;
  white-space: pre-wrap;
  color: var(--ig-ink);
  font-size: 0.83rem;
}
.ig-thumb {
  width: 100%;
  border: 1px solid var(--ig-line);
  border-radius: 6px;
  margin-top: 0.5rem;
}
*:focus-visible { outline: 2px solid var(--ig-amber); outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: 0.01ms !important; transition-duration: 0.01ms !important; }
}
</style>
"""


def configure_page(title: str) -> None:
    st.set_page_config(
        page_title=f"{title} · IndustrialGuard AI",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def inject_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_intro(title: str, description: str, eyebrow: str | None = None) -> None:
    eyebrow_html = (
        f'<div class="ig-eyebrow">{html.escape(eyebrow)}</div>' if eyebrow else ""
    )
    st.markdown(
        f'<div class="ig-title">{eyebrow_html}<h1>{html.escape(title)}</h1>'
        f'<p>{html.escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def section(title: str, note: str | None = None) -> None:
    st.markdown(f"## {html.escape(title)}", unsafe_allow_html=True)
    if note:
        st.markdown(
            f'<div class="ig-section-note">{html.escape(note)}</div>',
            unsafe_allow_html=True,
        )


def note(text: str) -> None:
    st.markdown(
        f'<div class="ig-note">{html.escape(text)}</div>', unsafe_allow_html=True
    )


def empty_state(text: str, action: str | None = None) -> None:
    body = html.escape(text)
    if action:
        body += f"<br><span class='ig-code'>{html.escape(action)}</span>"
    st.markdown(f'<div class="ig-empty">{body}</div>', unsafe_allow_html=True)


def signal_strip(items: Iterable[tuple[str, Any, str]]) -> None:
    """Render compact status cards: (label, value, state)."""
    cards = []
    for label, value, state in items:
        color = _STATE_COLOR.get(state, BLUE)
        cards.append(
            "<div class='ig-signal' style='border-left-color:{}'>"
            "<div class='ig-signal-label'>{}</div>"
            "<div class='ig-signal-value'>{}</div></div>".format(
                color, html.escape(str(label)), html.escape(_display(value))
            )
        )
    st.markdown(
        f'<div class="ig-signal-row">{"".join(cards)}</div>', unsafe_allow_html=True
    )


def pills(items: Iterable[tuple[str, str]]) -> None:
    rendered = []
    for label, state in items:
        color = _STATE_COLOR.get(state, BLUE)
        rendered.append(
            f"<span class='ig-pill' style='color:{color}'>{html.escape(label)}</span>"
        )
    st.markdown("".join(rendered), unsafe_allow_html=True)


def metric_grid(metrics: dict[str, Any], *, precision: int = 2) -> None:
    if not metrics:
        empty_state("No metrics are available for this selection.")
        return
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics.items()):
        if value is None:
            column.metric(label, "—")
        elif isinstance(value, (int, float)):
            column.metric(label, f"{value:.{precision}f}")
        else:
            column.metric(label, str(value))


def show_frame(frame: pd.DataFrame, *, height: int | None = None) -> None:
    if frame is None or frame.empty:
        empty_state("No rows are available for this artifact.")
        return
    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True,
        height=height,
    )


def bar_chart(
    frame: pd.DataFrame,
    *,
    category: str,
    value: str,
    title: str | None = None,
    horizontal: bool = True,
    color: str = AMBER,
    percentage: bool = False,
) -> None:
    data = frame.dropna(subset=[category, value]).copy()
    if data.empty:
        empty_state(f"No chartable values for {value}.")
        return
    if horizontal:
        data = data.sort_values(value, ascending=True)
        figure = go.Figure(
            go.Bar(
                x=data[value],
                y=data[category].astype(str),
                orientation="h",
                marker_color=color,
                text=data[value],
                texttemplate="%{text:.3s}",
                textposition="outside",
            )
        )
        figure.update_layout(xaxis_title=value.replace("_", " "), yaxis_title=None)
    else:
        figure = go.Figure(
            go.Bar(
                x=data[category].astype(str),
                y=data[value],
                marker_color=color,
                text=data[value],
                texttemplate="%{text:.3s}",
                textposition="outside",
            )
        )
        figure.update_layout(xaxis_title=category.replace("_", " "), yaxis_title=value.replace("_", " "))
    figure.update_layout(
        title=title,
        height=max(260, 32 * len(data) + 90 if horizontal else 360),
        margin=dict(l=10, r=20, t=45 if title else 20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=INK, size=11),
        xaxis=dict(gridcolor=LINE, zerolinecolor=LINE),
        yaxis=dict(gridcolor=LINE, zerolinecolor=LINE),
        bargap=0.28,
    )
    if percentage:
        figure.update_layout(xaxis_tickformat=".0%" if horizontal else None)
        if not horizontal:
            figure.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displayModeBar": False, "responsive": True},
    )


def show_figure(path: str | Path | None, caption: str | None = None) -> None:
    if path is None or not Path(path).exists():
        empty_state("The referenced figure has not been generated.")
        return
    st.image(str(path), caption=caption, use_container_width=True)


def code_block(text: str) -> None:
    st.markdown(
        f'<div class="ig-code">{html.escape(text)}</div>', unsafe_allow_html=True
    )


def _display(value: Any) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:.1f}"
    return str(value)
