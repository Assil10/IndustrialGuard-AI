"""End-to-end, leakage-free preprocessing for one C-MAPSS subset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Config, load_config, resolve_path
from ..features.scaling import (
    drop_uninformative_sensors,
    fit_scaler,
    save_scaler,
    transform_frame,
)
from ..logging_utils import get_logger
from ..utils.io import read_json, utc_now, write_dataframe, write_json
from .labels import add_rul_column, add_test_rul_column
from .parser import SETTING_COLUMNS, load_subset
from .splits import apply_split, build_split_manifest
from .windows import build_last_windows, build_windows

logger = get_logger("industrialguard.data.pipeline")

SPLITS = ("train", "calibration", "validation", "test")


def prepare_subset(
    subset: str,
    *,
    data_config: Config | None = None,
) -> dict:
    """Prepare row-level splits and supervised windows for a C-MAPSS subset.

    The function:
      1. parses raw train/test/RUL files;
      2. creates capped RUL labels (official test RUL is evaluation-only);
      3. assigns engines to train/calibration/validation before any windowing;
      4. removes constant sensors using training engines only;
      5. fits a scaler on training-engine rows only;
      6. builds windows that never cross engine boundaries;
      7. persists arrays, manifests and the scaler artifact.

    Returns a JSON-serializable summary.
    """
    config = data_config or load_config("data")
    subset = subset.upper()
    raw_dir = config.path("paths.raw_dir")
    processed_dir = config.path("paths.processed_dir", create=True)
    artifacts_dir = config.path("paths.artifacts_dir", create=True)
    experiment_dir = artifacts_dir / "experiments"
    experiment_dir.mkdir(parents=True, exist_ok=True)

    cap = int(config.get_nested("labels.cap", 125))
    capped = bool(config.get_nested("labels.enabled", True))
    seq_len = int(config.get_nested("windows.sequence_length", 30))
    stride = int(config.get_nested("windows.stride", 1))
    scaler_name = str(config.get_nested("preprocessing.scaler", "standard"))
    val_fraction = float(config.get_nested("splitting.validation_fraction", 0.20))
    cal_fraction = float(config.get_nested("splitting.calibration_fraction", 0.15))
    seed = int(config.get_nested("splitting.shuffle_seed", 42))

    tables = load_subset(subset, raw_dir=raw_dir)
    train_labelled = add_rul_column(tables["train"], cap=cap, capped=capped)
    test_labelled = add_test_rul_column(tables["test"], tables["rul"], cap=cap, capped=capped)

    split_manifest = build_split_manifest(
        train_labelled,
        validation_fraction=val_fraction,
        calibration_fraction=cal_fraction,
        seed=seed,
        subset=subset,
    )
    write_json(split_manifest, experiment_dir / f"{subset}_split_manifest.json")
    grouped = apply_split(train_labelled, split_manifest)
    grouped["test"] = test_labelled

    drops = drop_uninformative_sensors(
        grouped["train"],
        configured_drops=config.get_nested("preprocessing.drop_sensors", []) or [],
        threshold=float(config.get_nested("preprocessing.constant_threshold", 1e-8)),
    )
    if not bool(config.get_nested("preprocessing.drop_constant_sensors", True)):
        drops = [str(value) for value in config.get_nested("preprocessing.drop_sensors", []) or []]

    sensor_columns = [f"s{i}" for i in range(1, 22)]
    retained_sensors = [column for column in sensor_columns if column not in drops]
    feature_columns = [*SETTING_COLUMNS, *retained_sensors]

    scaler = fit_scaler(grouped["train"], feature_columns, name=scaler_name)
    scaler_path = artifacts_dir / "registry" / "scalers" / f"{subset}_{scaler_name}.joblib"
    save_scaler(scaler, scaler_path)

    arrays: dict[str, np.ndarray] = {}
    shapes: dict[str, dict] = {}
    row_counts: dict[str, int] = {}

    for split in SPLITS:
        frame = grouped[split]
        scaled = transform_frame(frame, scaler, feature_columns)
        write_dataframe(scaled, processed_dir / f"{subset}_{split}_scaled.parquet")

        if split == "test":
            # One final-cycle window per official test engine. Ground truth is used
            # only as evaluation labels, never for fitting or calibration.
            X, y, meta = build_last_windows(
                scaled,
                feature_columns=feature_columns,
                target_column="rul",
                sequence_length=seq_len,
            )
        else:
            X, y, meta = build_windows(
                scaled,
                feature_columns=feature_columns,
                target_column="rul",
                sequence_length=seq_len,
                stride=stride,
            )
        arrays[f"X_{split}"] = X
        arrays[f"y_{split}"] = y  # type: ignore[assignment]
        write_dataframe(meta, processed_dir / f"{subset}_{split}_meta.csv")
        shapes[split] = {
            "X": list(X.shape),
            "y": list(np.asarray(y).shape),
        }
        row_counts[split] = int(len(frame))
        logger.info("%s %s: %d windows from %d rows", subset, split, len(X), len(frame))

    np.savez_compressed(processed_dir / f"{subset}_windows.npz", **arrays)

    summary = {
        "subset": subset,
        "created_at": utc_now(),
        "config": {
            "rul_cap": cap,
            "rul_capped": capped,
            "sequence_length": seq_len,
            "stride": stride,
            "scaler": scaler_name,
            "validation_fraction": val_fraction,
            "calibration_fraction": cal_fraction,
            "seed": seed,
        },
        "feature_columns": feature_columns,
        "dropped_sensors": drops,
        "n_features": len(feature_columns),
        "row_counts": row_counts,
        "window_shapes": shapes,
        "split_manifest": str((experiment_dir / f"{subset}_split_manifest.json").resolve()),
        "scaler_path": str(scaler_path.resolve()),
        "windows_path": str((processed_dir / f"{subset}_windows.npz").resolve()),
        "leakage_controls": [
            "scaler fitted on training engines only",
            "constant sensors detected on training engines only",
            "engine-grouped splits constructed before windowing",
            "official test RUL used only as evaluation labels",
        ],
    }
    write_json(summary, experiment_dir / f"{subset}_preprocessing.json")
    logger.info("Preprocessing complete for %s (%d features)", subset, len(feature_columns))
    return summary


def load_prepared(subset: str, *, data_config: Config | None = None) -> dict:
    """Load arrays and metadata produced by :func:`prepare_subset`."""
    config = data_config or load_config("data")
    subset = subset.upper()
    processed_dir = config.path("paths.processed_dir")
    experiment_dir = config.path("paths.artifacts_dir") / "experiments"
    summary = read_json(experiment_dir / f"{subset}_preprocessing.json")

    with np.load(processed_dir / f"{subset}_windows.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}

    result = dict(arrays)
    result["summary"] = summary
    result["metadata"] = {
        split: pd.read_csv(processed_dir / f"{subset}_{split}_meta.csv") for split in SPLITS
    }
    return result


def processed_frame(subset: str, split: str, *, data_config: Config | None = None) -> pd.DataFrame:
    """Read a scaled row-level split (CSV or parquet)."""
    directory = (data_config or load_config("data")).path("paths.processed_dir")
    parquet_path = directory / f"{subset}_{split}_scaled.parquet"
    csv_path = parquet_path.with_suffix(".csv")
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(f"No processed frame for {subset}/{split}")
