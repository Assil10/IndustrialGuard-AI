"""CLI for training and evaluating RUL models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402
from industrialguard.models.trainer import train_baselines  # noqa: E402

logger = setup_logging("industrialguard.train")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--subsets", nargs="+", help="Explicit list of subsets to train")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--models", nargs="+", default=["rf", "xgb"])
    args = parser.parse_args()

    data_cfg = load_config("data")
    if args.subsets:
        subsets = [value.upper() for value in args.subsets]
    elif args.all:
        subsets = list(data_cfg.get_nested("dataset.subsets", ["FD001"]))
    else:
        subsets = [args.subset.upper()]

    for subset in subsets:
        comparison = train_baselines(
            subset,
            model_names=args.models,
            training_config=load_config("training"),
            data_config=data_cfg,
        )
        for name, record in comparison["models"].items():
            logger.info(
                "%s/%s -> MAE %.3f | RMSE %.3f | NASA %.3f",
                subset,
                name,
                record["test_metrics"]["mae"],
                record["test_metrics"]["rmse"],
                record["test_metrics"]["nasa_score"],
            )


if __name__ == "__main__":
    main()
