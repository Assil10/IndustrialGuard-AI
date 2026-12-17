"""Run exploratory analysis on downloaded C-MAPSS subsets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config  # noqa: E402
from industrialguard.data.eda import generate_eda_report  # noqa: E402
from industrialguard.data.parser import load_subset  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402

logger = setup_logging("industrialguard.eda")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", default=["FD001"])
    parser.add_argument("--cap", type=int, default=125)
    args = parser.parse_args()

    config = load_config("data")
    raw_dir = config.path("paths.raw_dir")
    output_dir = config.path("paths.artifacts_dir") / "experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    for subset in [value.upper() for value in args.subsets]:
        logger.info("Loading %s", subset)
        tables = load_subset(subset, raw_dir=raw_dir)
        generate_eda_report(tables, subset=subset, cap=args.cap, output_dir=output_dir)


if __name__ == "__main__":
    main()
