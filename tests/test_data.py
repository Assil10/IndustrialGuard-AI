"""Unit tests for parsing, labeling, splitting, and windowing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from industrialguard.data.labels import add_rul_column, add_test_rul_column, engine_max_cycles
from industrialguard.data.parser import (
    COLUMN_NAMES,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
    parse_cmapss_file,
    validate_trajectories,
)
from industrialguard.data.splits import apply_split, build_split_manifest, engine_grouped_split
from industrialguard.data.windows import build_last_windows, build_windows


def synthetic_trajectory(n_engines: int = 12, n_cycles: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    rows = []
    for engine_id in range(1, n_engines + 1):
        for cycle in range(1, n_cycles + 1):
            settings = rng.normal(size=3)
            sensors = rng.normal(loc=cycle / n_cycles, size=21)
            rows.append([engine_id, cycle, *settings, *sensors])
    return pd.DataFrame(rows, columns=COLUMN_NAMES)


def write_trajectory(path, frame: pd.DataFrame) -> None:
    np.savetxt(path, frame.to_numpy(), delimiter=" ", fmt="%.6f")


def test_parse_cmapss_file(tmp_path):
    frame = synthetic_trajectory(n_engines=3, n_cycles=10)
    path = tmp_path / "train_FD001.txt"
    write_trajectory(path, frame)

    parsed = parse_cmapss_file(path)
    assert parsed.shape == (30, 26)
    assert list(parsed.columns) == COLUMN_NAMES
    assert parsed["engine_id"].dtype == np.int16
    assert parsed["cycle"].dtype == np.int32
    assert np.isfinite(parsed[SENSOR_COLUMNS].to_numpy()).all()


def test_parse_rejects_missing_int_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_cmapss_file(tmp_path / "missing.txt")


def test_validate_rejects_duplicate_cycles():
    frame = synthetic_trajectory(n_engines=2, n_cycles=5)
    frame.loc[1, "cycle"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        validate_trajectories(frame)


def test_max_cycles_and_capped_rul():
    frame = synthetic_trajectory(n_engines=2, n_cycles=10)
    max_cycles = engine_max_cycles(frame)
    assert max_cycles.to_dict() == {1: 10, 2: 10}

    labelled = add_rul_column(frame, cap=5, capped=True)
    assert labelled["rul"].max() == 5
    assert labelled.loc[labelled["engine_id"] == 1, "rul"].iloc[-1] == 0
    assert labelled.loc[labelled["engine_id"] == 1, "rul"].iloc[0] == 5

    uncapped = add_rul_column(frame, capped=False)
    assert uncapped["rul"].max() == 9
    assert "rul" not in frame.columns  # input must not be mutated


def test_add_test_rul_column_uses_final_truth():
    frame = synthetic_trajectory(n_engines=2, n_cycles=10).groupby("engine_id", as_index=False).head(6)
    truth = pd.DataFrame({"engine_id": [1, 2], "rul": [20, 30]})
    labelled = add_test_rul_column(frame, truth, cap=125, capped=True)

    engine_1 = labelled.loc[labelled["engine_id"] == 1].sort_values("cycle")
    assert engine_1["rul"].iloc[-1] == 20
    assert engine_1["rul"].iloc[0] == 25  # final_rul 20 + (last_cycle 6 - cycle 1)


def test_engine_grouped_split_is_disjoint_and_seeded():
    ids = range(1, 21)
    a = engine_grouped_split(ids, seed=42)
    b = engine_grouped_split(ids, seed=42)
    assert a == b
    all_ids = a["train"] + a["calibration"] + a["validation"]
    assert len(all_ids) == len(set(all_ids)) == 20
    assert set(a["calibration"]).isdisjoint(a["train"])
    assert set(a["validation"]).isdisjoint(a["train"])


def test_build_split_manifest_and_apply():
    frame = synthetic_trajectory(n_engines=12, n_cycles=8)
    manifest = build_split_manifest(frame, subset="FD001")
    groups = apply_split(frame, manifest)
    assert set(groups) == {"train", "calibration", "validation"}
    assert len(groups["train"]) + len(groups["calibration"]) + len(groups["validation"]) == len(frame)


def test_build_windows_does_not_cross_engines():
    frame = synthetic_trajectory(n_engines=3, n_cycles=10)
    labelled = add_rul_column(frame, cap=125, capped=True)
    X, y, meta = build_windows(
        labelled,
        feature_columns=[*SETTING_COLUMNS, *SENSOR_COLUMNS[:3]],
        sequence_length=5,
        stride=2,
    )
    assert X.shape == (3 * 3, 5, 6)  # endpoints 5, 7, 9 for each engine
    assert y.shape == (9,)
    assert meta["engine_id"].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert list(meta["cycle"]) == [5, 7, 9, 5, 7, 9, 5, 7, 9]


def test_build_windows_rejects_short_engines():
    frame = synthetic_trajectory(n_engines=2, n_cycles=3)
    labelled = add_rul_column(frame, cap=125, capped=True)
    with pytest.raises(ValueError, match="shorter"):
        build_windows(labelled, feature_columns=SENSOR_COLUMNS[:3], sequence_length=5)


def test_build_last_windows_returns_one_row_per_engine():
    frame = synthetic_trajectory(n_engines=4, n_cycles=12)
    labelled = add_rul_column(frame, cap=125, capped=True)
    X, y, meta = build_last_windows(
        labelled,
        feature_columns=SENSOR_COLUMNS[:4],
        target_column="rul",
        sequence_length=7,
    )
    assert X.shape == (4, 7, 4)
    assert y is not None and y.shape == (4,)
    assert meta["engine_id"].tolist() == [1, 2, 3, 4]
    assert meta["cycle"].tolist() == [12, 12, 12, 12]
