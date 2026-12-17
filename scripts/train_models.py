"""CLI for training and evaluating RUL models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402
from industrialguard.models.trainer import (  # noqa: E402
    merge_model_comparisons,
    train_baselines,
    train_deep_models,
)

logger = setup_logging("industrialguard.train")

BASELINES = {"rf", "random_forest", "xgb", "xgboost"}
DEEP = {"lstm", "gru"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--subsets", nargs="+", help="Explicit list of subsets to train")
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["rf", "xgb", "lstm", "gru"],
        help="Model names: rf, xgb, lstm, gru",
    )
    args = parser.parse_args()

    data_cfg = load_config("data")
    train_cfg = load_config("training")
    if args.subsets:
        subsets = [value.upper() for value in args.subsets]
    elif args.all:
        subsets = list(data_cfg.get_nested("dataset.subsets", ["FD001"]))
    else:
        subsets = [args.subset.upper()]

    names = [name.lower() for name in args.models]
    baseline_names = [name for name in names if name in BASELINES]
    deep_names = [name for name in names if name in DEEP]
    unknown = set(names).difference(BASELINES | DEEP)
    if unknown:
        raise SystemExit(f"Unknown model names: {sorted(unknown)}")

    for subset in subsets:
        if baseline_names:
            train_baselines(
                subset,
                model_names=baseline_names,
                training_config=train_cfg,
                data_config=data_cfg,
            )
        if deep_names:
            train_deep_models(
                subset,
                model_names=deep_names,
                training_config=train_cfg,
                data_config=data_cfg,
            )
        leaderboard = merge_model_comparisons(subset)
        for name, record in leaderboard["models"].items():
            metrics = record["test_metrics"]
            logger.info(
                "%s/%s -> MAE %.3f | RMSE %.3f | NASA %.3f",
                subset,
                name,
                metrics["mae"],
                metrics["rmse"],
                metrics["nasa_score"],
            )


if __name__ == "__main__":
    main()
