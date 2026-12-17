"""Tests for scaling and the preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd

from industrialguard.config import Config, load_config
from industrialguard.data.pipeline import load_prepared, prepare_subset
from industrialguard.features.scaling import (
    apply_scaler_to_windows,
    drop_uninformative_sensors,
    fit_scaler,
    transform_frame,
)
from tests.test_data import COLUMN_NAMES, synthetic_trajectory


def test_drop_uninformative_sensors_uses_training_data_only():
    frame = synthetic_trajectory(n_engines=3, n_cycles=8)
    frame["s1"] = 7.0
    frame["s5"] = -1.0
    dropped = drop_uninformative_sensors(frame, threshold=1e-8)
    assert "s1" in dropped and "s5" in dropped
    assert "s2" not in dropped


def test_scaler_fit_on_train_only_and_window_application():
    frame = synthetic_trajectory(n_engines=5, n_cycles=12)
    columns = ["setting_1", "setting_2", "s2", "s3"]
    train = frame.loc[frame["engine_id"] <= 3]
    other = frame.loc[frame["engine_id"] > 3]

    scaler = fit_scaler(train, columns, name="standard")
    scaled_train = transform_frame(train, scaler, columns)
    assert np.allclose(scaled_train[columns].mean(axis=0), 0.0, atol=1e-5)

    scaled_other = transform_frame(other, scaler, columns)
    assert not np.allclose(scaled_other[columns].mean(axis=0), 0.0, atol=1e-2)

    windows = np.random.default_rng(1).normal(size=(6, 4, len(columns))).astype("float32")
    scaled_windows = apply_scaler_to_windows(windows, scaler)
    assert scaled_windows.shape == windows.shape
    assert scaled_windows.dtype == np.float32


def write_synthetic_raw(directory):
    directory.mkdir(parents=True, exist_ok=True)
    frame = synthetic_trajectory(n_engines=14, n_cycles=45)
    frame["s1"] = 3.0  # constant -> must be dropped
    np.savetxt(directory / "train_FD005.txt", frame.to_numpy(), delimiter=" ", fmt="%.6f")
    test = frame.groupby("engine_id", as_index=False).head(35)
    np.savetxt(directory / "test_FD005.txt", test.to_numpy(), delimiter=" ", fmt="%.6f")
    np.savetxt(directory / "RUL_FD005.txt", np.full(14, 42), fmt="%d")
    return frame


def test_prepare_subset_end_to_end(tmp_path):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    artifacts_dir = tmp_path / "artifacts"
    write_synthetic_raw(raw_dir)

    config: Config = load_config("data")
    config["paths"] = {
        "raw_dir": str(raw_dir),
        "processed_dir": str(processed_dir),
        "artifacts_dir": str(artifacts_dir),
    }
    config["windows"] = {"sequence_length": 10, "stride": 5}

    summary = prepare_subset("FD005", data_config=config)
    assert "s1" in summary["dropped_sensors"]
    assert "setting_1" in summary["feature_columns"]
    assert summary["n_features"] == 23  # 3 settings + 20 sensors after dropping s1
    assert (artifacts_dir / "registry" / "scalers" / "FD005_standard.joblib").exists()
    assert (processed_dir / "FD005_windows.npz").exists()

    prepared = load_prepared("FD005", data_config=config)
    for split in ("train", "calibration", "validation", "test"):
        X = prepared[f"X_{split}"]
        y = prepared[f"y_{split}"]
        assert X.ndim == 3 and X.shape[2] == 23
        assert y.shape == (X.shape[0],)
        assert np.isfinite(X).all() and np.isfinite(y).all()
    assert prepared["summary"]["leakage_controls"]
    assert set(prepared["metadata"]) == {"train", "calibration", "validation", "test"}
