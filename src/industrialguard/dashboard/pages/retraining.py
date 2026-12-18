"""Champion/challenger retraining episode view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import data, theme


def render(subset: str) -> None:
    theme.page_intro(
        "Retraining",
        "A drift alert opens an episode, but labeled data is still required. The challenger is fitted on simulated newly labeled engines; the remaining engines form the untouched gate set.",
        eyebrow=f"{subset} · governance",
    )

    record = data.load_retraining(subset) or {}
    if not record:
        theme.empty_state(
            "No retraining episode is available.",
            "python scripts/run_retraining.py --subset " + subset + " --approve",
        )
        return

    decision = record.get("decision", "—")
    state = {
        "promoted": "ok",
        "pending_approval": "warn",
        "rejected": "critical",
        "blocked_by_trigger": "watch",
    }.get(decision, "neutral")
    theme.signal_strip(
        [
            ("Decision", decision, state),
            ("Champion before", record.get("champion_version_before"), "neutral"),
            ("Champion after", record.get("champion_version_after", record.get("champion_version_before")), "stable"),
            ("Gate engines", record.get("n_gate_engines"), "neutral"),
            ("Operator approval", record.get("approval_requested"), "warn"),
        ]
    )
    theme.note(record.get("reason", "No reason was recorded."))

    trigger = record.get("trigger", {}) or {}
    theme.section("Trigger checklist")
    trigger_frame = pd.DataFrame(
        [{"requirement": key.replace("_", " "), "value": value} for key, value in trigger.items()]
    )
    theme.show_frame(trigger_frame)

    subgroups = record.get("subgroups", {}) or {}
    theme.section("Data separation")
    st.caption(
        f"Newly labeled engines: {_ids(subgroups.get('new_labeled'))} · "
        f"Gate engines: {_ids(subgroups.get('gate'))}"
    )

    theme.section("Validation gates")
    gates = (record.get("gates", {}) or {}).get("gates", {}) or {}
    gate_frame = pd.DataFrame(
        [
            {
                "gate": name,
                "passed": bool(payload.get("passed", False)),
                "relative_change": payload.get("relative_change"),
                "limit": payload.get("limit"),
                "detail": _detail(payload),
            }
            for name, payload in gates.items()
        ]
    )
    theme.show_frame(gate_frame)

    champion = record.get("champion_evaluation", {}) or {}
    challenger = record.get("challenger_evaluation", {}) or {}
    comparison = pd.DataFrame(
        [
            {
                "stage": "champion",
                "mae": (champion.get("metrics") or {}).get("mae"),
                "rmse": (champion.get("metrics") or {}).get("rmse"),
                "nasa_score": (champion.get("metrics") or {}).get("nasa_score"),
                "coverage_90": champion.get("coverage"),
            },
            {
                "stage": "challenger",
                "mae": (challenger.get("metrics") or {}).get("mae"),
                "rmse": (challenger.get("metrics") or {}).get("rmse"),
                "nasa_score": (challenger.get("metrics") or {}).get("nasa_score"),
                "coverage_90": challenger.get("coverage"),
            },
        ]
    )
    theme.section("Gate-set comparison")
    theme.show_frame(comparison)
    theme.bar_chart(
        comparison.melt(id_vars="stage", value_vars=["mae", "rmse", "nasa_score"], var_name="metric", value_name="value"),
        category="metric",
        value="value",
        color=theme.AMBER,
        title="Error metrics on untouched gate engines",
    )

    champion_entry = (
        data.load_registry().get("models", {}).get(subset, {}).get("champion", {})
    )
    if champion_entry:
        theme.section("Registry state")
        st.json(champion_entry)

    figures = [path for path in data.figures_for(subset) if "retraining" in path.name.lower()]
    if figures:
        theme.show_figure(figures[0])

    theme.note(
        "A gate failure leaves the champion unchanged and records the rejected candidate. Promotion also requires explicit operator approval; rollback restores the previous version from the registry log."
    )


def _detail(payload: dict) -> str:
    for key in ("challenger_coverage", "n_gate_engines", "mae_change", "nasa_score_change"):
        if key in payload:
            return f"{key.replace('_', ' ')}: {payload[key]}"
    return ""


def _ids(values) -> str:
    if not values:
        return "none"
    return ", ".join(str(value) for value in values)
