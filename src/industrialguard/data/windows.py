"""Supervised time-series window construction.

Windows never cross engine boundaries. Each sample predicts the RUL at the final
cycle of its window.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def build_windows(
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_column: str = "rul",
    sequence_length: int = 30,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Build sliding windows from engine trajectories.

    Args:
        frame: DataFrame sorted implicitly by engine and cycle (sorting is applied here).
        feature_columns: Sensor/setting columns used as model inputs.
        target_column: Column providing the target at each window's last cycle.
        sequence_length: Number of consecutive cycles per sample.
        stride: Step between consecutive window endpoints.

    Returns:
        ``(X, y, metadata)`` where ``X`` has shape ``(n_samples, sequence_length,
        n_features)``, ``y`` has shape ``(n_samples,)``, and ``metadata`` records the
        engine and cycle of each window endpoint.

    Raises:
        ValueError: If parameters are invalid or an engine is shorter than the window.
    """
    if sequence_length < 2:
        raise ValueError("sequence_length must be >= 2")
    if stride < 1:
        raise ValueError("stride must be >= 1")
    missing = set(feature_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    if target_column not in frame.columns:
        raise ValueError(f"Missing target column: {target_column}")

    ordered = frame.sort_values(["engine_id", "cycle"], kind="stable")
    features: list[np.ndarray] = []
    targets: list[float] = []
    meta_rows: list[dict] = []

    for engine_id, group in ordered.groupby("engine_id", sort=True):
        values = group.loc[:, list(feature_columns)].to_numpy(dtype="float32")
        target_values = group[target_column].to_numpy(dtype="float32")
        cycles = group["cycle"].to_numpy()
        if len(group) < sequence_length:
            raise ValueError(
                f"Engine {engine_id} has {len(group)} cycles, shorter than "
                f"sequence_length={sequence_length}"
            )
        for end in range(sequence_length - 1, len(group), stride):
            start = end - sequence_length + 1
            features.append(values[start : end + 1])
            targets.append(target_values[end])
            meta_rows.append(
                {"engine_id": int(engine_id), "cycle": int(cycles[end]), "target": float(target_values[end])}
            )

    if not features:
        raise ValueError("No windows could be constructed")
    return (
        np.stack(features).astype("float32"),
        np.asarray(targets, dtype="float32"),
        pd.DataFrame(meta_rows),
    )


def build_last_windows(
    frame: pd.DataFrame,
    *,
    feature_columns: Sequence[str],
    target_column: str | None = None,
    sequence_length: int = 30,
    pad_short: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    """Build exactly one window per engine: its final ``sequence_length`` cycles.

    This is the standard inference view for test engines, whose trajectories are
    truncated before failure. Some C-MAPSS test engines have fewer than 30 observed
    cycles. When ``pad_short`` is true, the earliest observation is repeated at the
    start of the window so every engine still yields one sample; the metadata records
    the number of padded steps.
    """
    if sequence_length < 2:
        raise ValueError("sequence_length must be >= 2")
    ordered = frame.sort_values(["engine_id", "cycle"], kind="stable")
    features: list[np.ndarray] = []
    targets: list[float] = []
    meta_rows: list[dict] = []
    has_target = target_column is not None and target_column in ordered.columns

    for engine_id, group in ordered.groupby("engine_id", sort=True):
        if len(group) < sequence_length and not pad_short:
            raise ValueError(f"Engine {engine_id} is shorter than sequence_length={sequence_length}")
        n_pad = max(0, sequence_length - len(group))
        tail = group.tail(sequence_length)
        values = tail.loc[:, list(feature_columns)].to_numpy(dtype="float32")
        if n_pad:
            values = np.vstack([np.repeat(values[:1], n_pad, axis=0), values])
        features.append(values)
        cycles = tail["cycle"].to_numpy()
        meta_rows.append(
            {
                "engine_id": int(engine_id),
                "cycle": int(cycles[-1]),
                "n_cycles": int(len(group)),
                "padded_steps": int(n_pad),
            }
        )
        if has_target:
            target_value = float(tail[target_column].iloc[-1])
            targets.append(target_value)
            meta_rows[-1]["target"] = target_value

    X = np.stack(features).astype("float32")
    y = np.asarray(targets, dtype="float32") if has_target else None
    return X, y, pd.DataFrame(meta_rows)
