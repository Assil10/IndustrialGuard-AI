"""Exploratory data analysis for C-MAPSS subsets.

All statistics and figures are computed from real parsed data. Nothing is hardcoded.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import resolve_path  # noqa: E402
from ..logging_utils import get_logger  # noqa: E402
from ..utils.io import write_json  # noqa: E402
from .labels import add_rul_column  # noqa: E402
from .parser import SENSOR_COLUMNS, SETTING_COLUMNS, engine_summary  # noqa: E402

logger = get_logger("industrialguard.data.eda")


def _safe_corr(frame: pd.DataFrame, columns: list[str], target: str) -> pd.Series:
    subset = frame[columns + [target]].apply(pd.to_numeric, errors="coerce")
    return subset.corr(numeric_only=True)[target].drop(target).fillna(0.0)


def generate_eda_report(
    tables: dict[str, pd.DataFrame],
    *,
    subset: str,
    cap: int = 125,
    output_dir: str | Path = "artifacts/experiments",
) -> dict:
    """Compute EDA statistics and save publication-style figures for one subset.

    Returns a JSON-serializable summary written to
    ``artifacts/experiments/{subset}_eda.json``.
    """
    out = resolve_path(output_dir, create=True)
    train = add_rul_column(tables["train"], cap=cap, capped=True)
    test = tables["test"]
    rul = tables["rul"]

    per_engine_train = engine_summary(train)
    per_engine_test = engine_summary(test)
    constant_sensors = [
        col for col in SENSOR_COLUMNS if float(train[col].std(ddof=0)) < 1e-8
    ]
    rul_corr = _safe_corr(train, SENSOR_COLUMNS + SETTING_COLUMNS, "rul")
    cycle_corr = _safe_corr(train, SENSOR_COLUMNS, "cycle")

    summary: dict = {
        "subset": subset,
        "rul_cap": cap,
        "n_rows": {"train": int(len(train)), "test": int(len(test))},
        "n_engines": {"train": int(train["engine_id"].nunique()), "test": int(test["engine_id"].nunique())},
        "cycles": {
            "train": {
                "min": int(train["cycle"].min()),
                "max": int(train["cycle"].max()),
                "mean": float(train["cycle"].mean()),
            },
            "test": {
                "min": int(test["cycle"].min()),
                "max": int(test["cycle"].max()),
                "mean": float(test["cycle"].mean()),
            },
        },
        "rul": {
            "min": float(train["rul"].min()),
            "max": float(train["rul"].max()),
            "mean": float(train["rul"].mean()),
            "median": float(train["rul"].median()),
            "cap_fraction": float((train["rul"] >= cap).mean()),
        },
        "missing_values": int(train[train.columns].isna().sum().sum() + test[test.columns].isna().sum().sum()),
        "constant_sensors": constant_sensors,
        "engine_cycles_train": {
            "min": int(per_engine_train["n_cycles"].min()),
            "max": int(per_engine_train["n_cycles"].max()),
            "mean": float(per_engine_train["n_cycles"].mean()),
        },
        "engine_cycles_test": {
            "min": int(per_engine_test["n_cycles"].min()),
            "max": int(per_engine_test["n_cycles"].max()),
            "mean": float(per_engine_test["n_cycles"].mean()),
        },
        "sensor_rul_correlation": {k: float(v) for k, v in rul_corr.items()},
        "sensor_cycle_correlation": {k: float(v) for k, v in cycle_corr.items()},
        "operating_condition_proxy": {
            "setting_1_unique": int(train["setting_1"].nunique()),
            "setting_2_unique": int(train["setting_2"].nunique()),
            "setting_3_unique": int(train["setting_3"].nunique()),
        },
        "test_rul_truth": {
            "min": float(rul["rul"].min()),
            "max": float(rul["rul"].max()),
            "mean": float(rul["rul"].mean()),
        },
    }

    # RUL and trajectory-length distributions.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(train["rul"].values, bins=40, color="#2f81f7", edgecolor="#0b1a33")
    axes[0].set_title(f"{subset} capped training RUL distribution")
    axes[0].set_xlabel("RUL (cycles)")
    axes[0].set_ylabel("Rows")
    axes[1].hist(
        per_engine_train["n_cycles"].values,
        bins=25,
        color="#3fb950",
        edgecolor="#0b1a33",
        label="train",
        alpha=0.75,
    )
    axes[1].hist(
        per_engine_test["n_cycles"].values,
        bins=25,
        color="#d29922",
        edgecolor="#0b1a33",
        label="test",
        alpha=0.75,
    )
    axes[1].set_title("Engine trajectory lengths")
    axes[1].set_xlabel("Observed cycles")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / f"eda_{subset.lower()}_distributions.png", dpi=140)
    plt.close(fig)

    # Sensor correlations with RUL.
    ordered_corr = rul_corr.reindex(rul_corr.abs().sort_values(ascending=False).index)
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#3fb950" if value > 0 else "#f85149" for value in ordered_corr.values]
    ax.barh(ordered_corr.index[::-1], ordered_corr.values[::-1], color=colors[::-1])
    ax.axvline(0, color="#8b949e", linewidth=0.8)
    ax.set_title(f"{subset} sensor/settings correlation with capped RUL")
    ax.set_xlabel("Pearson correlation")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / f"eda_{subset.lower()}_rul_correlations.png", dpi=140)
    plt.close(fig)

    # Degradation trends for the four sensors most correlated with cycle.
    trend_sensors = cycle_corr.abs().sort_values(ascending=False).head(4).index.tolist()
    sampled_ids = sorted(train["engine_id"].unique())[:6]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, sensor in zip(axes.flat, trend_sensors):
        for engine_id in sampled_ids:
            group = train.loc[train["engine_id"] == engine_id]
            ax.plot(group["cycle"], group[sensor], linewidth=1.0, alpha=0.75, label=str(engine_id))
        ax.set_title(f"{sensor} (cycle corr={cycle_corr[sensor]:+.2f})")
        ax.set_xlabel("Cycle")
        ax.grid(alpha=0.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].legend(handles[:4], labels[:4], fontsize=8, title="Engine")
    fig.suptitle(f"{subset} sensor degradation trends (sample of engines)")
    fig.tight_layout()
    fig.savefig(out / f"eda_{subset.lower()}_degradation_trends.png", dpi=140)
    plt.close(fig)

    write_json(summary, out / f"{subset}_eda.json")
    logger.info(
        "EDA complete for %s: %d train rows, %d test rows, %d constant sensors",
        subset,
        len(train),
        len(test),
        len(constant_sensors),
    )
    return summary
