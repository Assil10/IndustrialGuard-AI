"""Parsing and validation of raw NASA C-MAPSS text files.

C-MAPSS files are whitespace-separated with no header. Each row has:
engine id, cycle, three operational settings, and 21 sensors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT

SETTING_COLUMNS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS = [f"s{i}" for i in range(1, 22)]
COLUMN_NAMES = ["engine_id", "cycle", *SETTING_COLUMNS, *SENSOR_COLUMNS]


def parse_cmapss_file(path: str | Path) -> pd.DataFrame:
    """Parse one raw C-MAPSS train/test file into a typed DataFrame.

    Args:
        path: Path to a whitespace-separated C-MAPSS file without a header.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the column count or types are inconsistent with C-MAPSS.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"C-MAPSS file not found: {resolved}")

    frame = pd.read_csv(resolved, sep=r"\s+", header=None, names=COLUMN_NAMES, engine="python")
    if frame.empty:
        raise ValueError(f"C-MAPSS file is empty: {resolved}")
    if frame.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"Expected {len(COLUMN_NAMES)} columns, got {frame.shape[1]}: {resolved}")

    frame["engine_id"] = pd.to_numeric(frame["engine_id"], errors="raise").astype("int16")
    frame["cycle"] = pd.to_numeric(frame["cycle"], errors="raise").astype("int32")
    numeric_cols = SETTING_COLUMNS + SENSOR_COLUMNS
    frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="raise").astype("float32")
    validate_trajectories(frame, source=str(resolved))
    return frame


def validate_trajectories(frame: pd.DataFrame, *, source: str = "dataframe") -> None:
    """Validate engine/cycle integrity and numeric sensor values.

    Raises:
        ValueError: If engines are missing, cycles are non-positive, cycles are not
            strictly increasing within an engine, or sensor values are not finite.
    """
    required = set(COLUMN_NAMES)
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns in {source}: {sorted(missing)}")
    if frame.empty:
        raise ValueError(f"No rows in {source}")
    if (frame["engine_id"] <= 0).any() or (frame["cycle"] <= 0).any():
        raise ValueError(f"Engine IDs and cycles must be positive in {source}")
    if frame.duplicated(["engine_id", "cycle"]).any():
        raise ValueError(f"Duplicate (engine_id, cycle) pairs in {source}")
    if not (frame.groupby("engine_id", sort=False)["cycle"].diff().fillna(1) > 0).all():
        raise ValueError(f"Cycles must strictly increase within each engine in {source}")
    numeric = frame[SETTING_COLUMNS + SENSOR_COLUMNS].to_numpy(dtype="float64", copy=False)
    if not np.isfinite(numeric).all():
        raise ValueError(f"Non-finite numeric values in {source}")


def parse_rul_file(path: str | Path) -> pd.DataFrame:
    """Parse a one-value-per-line RUL ground-truth file.

    Returns a DataFrame with ``engine_id`` assigned in ascending order, matching the
    official C-MAPSS convention.
    """
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    if not resolved.exists():
        raise FileNotFoundError(f"RUL file not found: {resolved}")
    values = pd.read_csv(resolved, header=None, sep=r"\s+").iloc[:, 0]
    values = pd.to_numeric(values, errors="raise")
    if values.isna().any():
        raise ValueError(f"Missing RUL values in {resolved}")
    return pd.DataFrame(
        {
            "engine_id": np.arange(1, len(values) + 1, dtype="int16"),
            "rul": values.astype("float32").to_numpy(),
        }
    )


def load_subset(
    subset: str,
    *,
    raw_dir: str | Path = "data/raw",
) -> dict[str, pd.DataFrame]:
    """Load train, test, and RUL tables for one C-MAPSS subset.

    Returns:
        Dictionary with keys ``train``, ``test`` and ``rul``.
    """
    subset = subset.upper()
    if not subset.startswith("FD") or not subset[2:].isdigit():
        raise ValueError(f"Invalid subset name: {subset}")
    directory = Path(raw_dir)
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    suffix = subset[2:]

    train = parse_cmapss_file(directory / f"train_{subset}.txt")
    test = parse_cmapss_file(directory / f"test_{subset}.txt")
    rul = parse_rul_file(directory / f"RUL_FD{suffix}.txt")

    test_engines = sorted(test["engine_id"].unique())
    expected_engines = list(range(1, len(rul) + 1))
    if test_engines != expected_engines:
        raise ValueError(
            f"RUL file for {subset} has {len(rul)} entries but test engines are {test_engines[:5]}..."
        )

    return {"train": train, "test": test, "rul": rul}


def engine_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return per-engine cycle counts and first/last cycle."""
    return (
        frame.groupby("engine_id", sort=True)["cycle"]
        .agg(n_cycles="size", first_cycle="min", last_cycle="max")
        .reset_index()
    )
