"""RUL label generation with configurable capping."""

from __future__ import annotations

import pandas as pd


def engine_max_cycles(frame: pd.DataFrame) -> pd.Series:
    """Return the maximum observed cycle per engine."""
    return frame.groupby("engine_id", sort=False)["cycle"].max()


def add_rul_column(
    frame: pd.DataFrame,
    *,
    cap: int | None = 125,
    capped: bool = True,
) -> pd.DataFrame:
    """Add a training RUL target: ``max_cycle_of_engine - cycle``.

    Training trajectories run to failure, so the final cycle has RUL 0. A conventional
    cap (default 125 cycles) is applied to reduce the influence of early-life data.

    Args:
        frame: Parsed training trajectories. Must contain ``engine_id`` and ``cycle``.
        cap: Maximum RUL value. Ignored when ``capped`` is False.
        capped: Whether to apply the cap.

    Returns:
        A copy with an added ``rul`` column (float32).
    """
    result = frame.copy()
    max_cycle = engine_max_cycles(result)
    rul = result["engine_id"].map(max_cycle) - result["cycle"]
    if capped:
        if cap is None or cap <= 0:
            raise ValueError("cap must be a positive integer when capped=True")
        rul = rul.clip(upper=cap)
    result["rul"] = rul.astype("float32")
    return result


def add_test_rul_column(
    test_frame: pd.DataFrame,
    rul_truth: pd.DataFrame,
    *,
    cap: int | None = 125,
    capped: bool = True,
) -> pd.DataFrame:
    """Attach evaluation RUL labels to truncated test trajectories.

    ``rul_truth`` gives the true RUL at each engine's **last observed cycle**. Earlier
    cycles receive ``final_rul + (last_cycle - cycle)``. This uses official ground truth
    only for evaluation; it must never be used to fit models or preprocessing.

    Args:
        test_frame: Parsed test trajectories.
        rul_truth: DataFrame with ``engine_id`` and ``rul`` columns.
        cap: Optional conventional RUL cap.
        capped: Whether to apply the cap.

    Returns:
        A copy of ``test_frame`` with an ``rul`` column.
    """
    required = {"engine_id", "rul"}
    if not required.issubset(rul_truth.columns):
        raise ValueError(f"rul_truth must contain columns {sorted(required)}")
    result = test_frame.copy()
    last_cycle = result.groupby("engine_id", sort=False)["cycle"].max()
    final_rul = rul_truth.set_index("engine_id")["rul"]
    missing = set(result["engine_id"].unique()).difference(final_rul.index)
    if missing:
        raise ValueError(f"Missing ground-truth RUL for engines: {sorted(missing)[:10]}")
    rul = result["engine_id"].map(final_rul) + (result["engine_id"].map(last_cycle) - result["cycle"])
    if capped:
        if cap is None or cap <= 0:
            raise ValueError("cap must be a positive integer when capped=True")
        rul = rul.clip(upper=cap)
    result["rul"] = rul.astype("float32")
    return result
