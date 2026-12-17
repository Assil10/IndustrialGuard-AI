"""CLI for drift-triggered champion/challenger retraining."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import load_config  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402
from industrialguard.retraining.pipeline import run_retraining  # noqa: E402

logger = setup_logging("industrialguard.retraining")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Operator approval required by config to promote a passing challenger",
    )
    args = parser.parse_args()

    record = run_retraining(
        args.subset.upper(),
        data_config=load_config("data"),
        training_config=load_config("training"),
        retraining_config=load_config("retraining"),
        approve=args.approve,
    )
    logger.info(
        "%s: decision=%s action=%s reason=%s",
        args.subset.upper(),
        record["decision"],
        record["action"],
        record.get("reason", ""),
    )


if __name__ == "__main__":
    main()
