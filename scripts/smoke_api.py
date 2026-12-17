"""Smoke-test the FastAPI service with locally prepared test windows."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from industrialguard.api.main import app  # noqa: E402
from industrialguard.config import load_config  # noqa: E402
from industrialguard.data.pipeline import load_prepared  # noqa: E402
from industrialguard.utils.io import utc_now, write_json  # noqa: E402

SUBSET = "FD001"


def main() -> None:
    client = TestClient(app)
    prepared = load_prepared(SUBSET, data_config=load_config("data"))
    sample = prepared["X_test"][:3]

    responses = {
        "health": client.get("/health", params={"subset": SUBSET}),
        "model_info": client.get("/model/info", params={"subset": SUBSET}),
        "predict": client.post(
            "/predict",
            json={
                "subset": SUBSET,
                "windows": sample.tolist(),
                "coverages": [0.90, 0.95],
            },
        ),
        "predict_window": client.post(
            "/predict/window",
            json={"subset": SUBSET, "window": sample[0].tolist(), "coverages": [0.90]},
        ),
        "drift_status": client.get("/drift/status", params={"subset": SUBSET}),
        "retraining_status": client.get("/retraining/status", params={"subset": SUBSET}),
    }
    for name, response in responses.items():
        assert response.status_code == 200, f"{name}: {response.status_code} {response.text}"
    assert len(responses["predict"].json()["predictions"]) == 3
    assert set(responses["predict"].json()["intervals"]) == {"0.90", "0.95"}

    payload = {
        "subset": SUBSET,
        "created_at": utc_now(),
        "endpoints": {
            name: {"status_code": response.status_code, "body": response.json()}
            for name, response in responses.items()
        },
    }
    target = write_json(
        payload, f"artifacts/experiments/{SUBSET}_api_smoke.json"
    )
    print(json.dumps({"artifact": str(target), "status": "ok"}, indent=2))


if __name__ == "__main__":
    main()
