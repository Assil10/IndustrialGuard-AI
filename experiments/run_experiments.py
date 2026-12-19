"""Run the local IndustrialGuard experiment workflow reproducibly.

This script orchestrates existing project scripts. It does NOT fabricate metrics.
It can skip expensive training when required artifacts already exist.

Examples:
  python experiments/run_experiments.py --subset FD001 --skip-train
  python experiments/run_experiments.py --subset FD001
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def exists(*parts: str) -> bool:
    return ROOT.joinpath(*parts).exists()


def model_artifact(subset: str, model: str) -> Path:
    name = model.lower()
    if name in {"rf", "random_forest", "xgb", "xgboost"}:
        return ROOT / "models" / f"{subset}_{'random_forest' if name in {'rf', 'random_forest'} else 'xgboost'}.joblib"
    return ROOT / "models" / f"{subset}_{name}.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Models to train. Defaults to rf xgb lstm gru for FD001 and rf xgb for other subsets.",
    )
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-train", action="store_true", help="Skip training when model artifacts already exist")
    parser.add_argument("--skip-uncertainty", action="store_true")
    parser.add_argument("--skip-drift", action="store_true")
    parser.add_argument("--skip-retraining", action="store_true")
    args = parser.parse_args()

    subset = args.subset.upper()
    py = sys.executable

    raw = ROOT / "data" / "raw" / f"train_{subset}.txt"
    if not args.skip_download and not raw.exists():
        run([py, "scripts/download_data.py", "--subsets", subset])

    processed = ROOT / "data" / "processed" / f"{subset}_windows.npz"
    if not args.skip_prepare and not processed.exists():
        run([py, "scripts/prepare_data.py", "--subset", subset])

    models = args.models or (["rf", "xgb", "lstm", "gru"] if subset == "FD001" else ["rf", "xgb"])
    if not args.skip_train:
        missing = [model for model in models if not model_artifact(subset, model).exists()]
        if missing:
            run([py, "scripts/train_models.py", "--subset", subset, "--models", *missing])
        else:
            print(f"Skipping training for {subset}; all artifacts exist: {', '.join(models)}")
    else:
        print(f"Skipping training for {subset} (--skip-train)")

    if not args.skip_uncertainty:
        if exists("data", "processed", f"{subset}_windows.npz") and exists("models", f"{subset}_xgboost.joblib"):
            run([py, "scripts/run_uncertainty.py", "--subset", subset, "--model", "xgboost"])
        else:
            print("Skipping uncertainty: missing processed data or model artifact")

    if not args.skip_drift:
        if exists("data", "processed", f"{subset}_windows.npz") and exists("models", f"{subset}_xgboost.joblib"):
            run([py, "scripts/run_drift.py", "--subset", subset, "--model", "xgboost"])
        else:
            print("Skipping drift: missing processed data or model artifact")

    if not args.skip_retraining:
        if exists("artifacts", "experiments", f"{subset}_drift_report.json"):
            run([py, "scripts/run_retraining.py", "--subset", subset])
        else:
            print("Skipping retraining: missing drift report artifact")

    print("Workflow complete. Review artifacts under artifacts/ and reports/.")


if __name__ == "__main__":
    main()
