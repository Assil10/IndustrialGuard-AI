"""Engine-level train/calibration/validation split construction."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ..utils.io import utc_now


def engine_grouped_split(
    engine_ids: Iterable[int],
    *,
    validation_fraction: float = 0.20,
    calibration_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Split engine IDs into disjoint train, calibration and validation groups.

    Splitting by engine (not row) prevents trajectory leakage. Fractions are applied
    to the total number of engines; the remainder forms the training split.

    Raises:
        ValueError: If fractions are invalid or too few engines are available.
    """
    ids = sorted(int(value) for value in set(engine_ids))
    if validation_fraction < 0 or calibration_fraction < 0:
        raise ValueError("Split fractions must be non-negative")
    if validation_fraction + calibration_fraction >= 1:
        raise ValueError("validation_fraction + calibration_fraction must be < 1")
    if len(ids) < 10:
        raise ValueError(f"Need at least 10 engines for a grouped split, got {len(ids)}")

    rng = np.random.default_rng(seed)
    shuffled = np.array(ids)
    rng.shuffle(shuffled)

    n_val = max(1, int(round(len(ids) * validation_fraction)))
    n_cal = max(1, int(round(len(ids) * calibration_fraction)))
    if n_val + n_cal >= len(ids):
        raise ValueError("Requested split fractions leave no training engines")

    validation = shuffled[:n_val]
    calibration = shuffled[n_val : n_val + n_cal]
    train = shuffled[n_val + n_cal :]
    return {
        "train": sorted(int(value) for value in train),
        "calibration": sorted(int(value) for value in calibration),
        "validation": sorted(int(value) for value in validation),
    }


def build_split_manifest(
    frame: pd.DataFrame,
    *,
    validation_fraction: float = 0.20,
    calibration_fraction: float = 0.15,
    seed: int = 42,
    subset: str = "FD001",
    strategy: str = "engine_grouped",
) -> dict:
    """Create a serializable manifest documenting one engine-grouped split."""
    engine_ids = frame["engine_id"].unique()
    groups = engine_grouped_split(
        engine_ids,
        validation_fraction=validation_fraction,
        calibration_fraction=calibration_fraction,
        seed=seed,
    )
    return {
        "subset": subset,
        "strategy": strategy,
        "seed": int(seed),
        "validation_fraction": float(validation_fraction),
        "calibration_fraction": float(calibration_fraction),
        "engine_ids": groups,
        "n_engines": {name: len(values) for name, values in groups.items()},
        "n_rows": {
            name: int(frame["engine_id"].isin(values).sum()) for name, values in groups.items()
        },
        "created_at": utc_now(),
    }


def apply_split(frame: pd.DataFrame, manifest: dict) -> dict[str, pd.DataFrame]:
    """Return DataFrames filtered to each split in ``manifest``."""
    groups = manifest.get("engine_ids")
    if not isinstance(groups, dict) or not {"train", "calibration", "validation"}.issubset(groups):
        raise ValueError("Manifest must define train/calibration/validation engine groups")
    return {
        name: frame.loc[frame["engine_id"].isin(values)].copy()
        for name, values in groups.items()
    }
