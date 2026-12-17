"""CLI for leakage-free C-MAPSS preprocessing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config  # noqa: E402
from industrialguard.data.pipeline import prepare_subset  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402

logger = setup_logging("industrialguard.prepare")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--all", action="store_true", help="Prepare all configured subsets")
    args = parser.parse_args()

    config = load_config("data")
    if args.all:
        subsets = list(config.get_nested("dataset.subsets", ["FD001"]))
    else:
        subsets = [args.subset.upper()]

    for subset in subsets:
        summary = prepare_subset(subset, data_config=config)
        logger.info(
            "%s features=%d dropped=%s shapes=%s",
            subset,
            summary["n_features"],
            summary["dropped_sensors"],
            summary["window_shapes"],
        )


if __name__ == "__main__":
    main()
