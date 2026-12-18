"""Report pipeline artifact status without mutating data or models.

This is a lightweight integration check for local runs: it confirms which subsets have
the expected persisted artifacts and whether the API/dashboard can be constructed from
them. It does not download data, train models, or publish anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from industrialguard.api.main import app  # noqa: E402
from industrialguard.api.service import _context  # noqa: E402
from industrialguard.config import PROJECT_ROOT, load_config  # noqa: E402
from industrialguard.utils.io import utc_now, write_json  # noqa: E402

REQUIRED = {
    "preprocessing": "artifacts/experiments/{subset}_preprocessing.json",
    "split_manifest": "artifacts/experiments/{subset}_split_manifest.json",
    "all_models": "artifacts/experiments/{subset}_all_models.json",
    "baseline_comparison": "artifacts/experiments/{subset}_baseline_comparison.json",
    "conformal": "artifacts/experiments/{subset}_conformal.json",
    "drift_report": "artifacts/experiments/{subset}_drift_report.json",
    "retraining": "artifacts/experiments/{subset}_retraining.json",
    "api_smoke": "artifacts/experiments/{subset}_api_smoke.json",
    "windows": "data/processed/{subset}_windows.npz",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    parser.add_argument("--subset-for-api", default="FD001")
    args = parser.parse_args()

    report = {
        "created_at": utc_now(),
        "subsets": {},
        "api_health": None,
    }
    for subset in [item.upper() for item in args.subsets]:
        files = {
            name: _exists(template.format(subset=subset))
            for name, template in REQUIRED.items()
        }
        files["any_model_metrics"] = files["all_models"] or files["baseline_comparison"]
        report["subsets"][subset] = files

    target = args.subset_for_api.upper()
    if report["subsets"].get(target, {}).get("windows") and report["subsets"].get(target, {}).get(
        "conformal"
    ):
        try:
            _context.cache_clear()
            with TestClient(app) as client:
                response = client.get("/health", params={"subset": target})
            report["api_health"] = {
                "subset": target,
                "status_code": response.status_code,
                "body": response.json() if response.status_code == 200 else response.text,
            }
        except Exception as exc:  # pragma: no cover - defensive smoke reporting
            report["api_health"] = {"subset": target, "error": str(exc)}
    else:
        report["api_health"] = {"subset": target, "skipped": "required artifacts missing"}

    out = write_json(report, "artifacts/experiments/pipeline_smoke.json")
    print(json.dumps({"artifact": str(out), "api_health": report["api_health"]}, indent=2))


def _exists(relative: str) -> bool:
    return (PROJECT_ROOT / relative).exists()


if __name__ == "__main__":
    main()
