# FastAPI service

The API exposes the registered champion model, split conformal intervals, and monitoring
status. It is intended for **local development**; no authentication is implemented and
the default launcher binds only to `127.0.0.1`.

```powershell
python scripts/serve_api.py --host 127.0.0.1 --port 8000
```

Interactive docs are available at `http://127.0.0.1:8000/docs`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service status, loaded model version, input shape |
| GET | `/model/info` | Champion metadata and validation metrics |
| POST | `/predict` | Batch RUL prediction with conformal intervals |
| POST | `/predict/window` | Single-window convenience endpoint |
| GET | `/drift/status` | Persisted drift report summary and ADWIN result |
| POST | `/drift/evaluate` | Compare a window batch with the training reference |
| GET | `/retraining/status` | Champion version and last retraining decision |

## Prediction request

```json
{
  "subset": "FD001",
  "windows": [[[0.1, 0.2, "... 18 features ..."]]],
  "coverages": [0.90, 0.95],
  "clip_nonnegative": true
}
```

`windows` must be a 3D array `[n_samples, 30, 18]` for FD001. Non-finite values,
incorrect timestep counts, or unsupported coverage levels return HTTP 400. The API does
not cap predictions at the RUL label cap of 125; it only clips negative values by
default, preserving the raw regression output for audit.

The service resolves the registered champion manifest first, then loads the model and the
conformal artifacts bound to that exact version. `/model/info` reports the resolved
`version` and `manifest_path`; if a manifest is unavailable it falls back to the
legacy unversioned artifacts and marks the version accordingly. Calibration artifacts
with a mismatched `model_version` are rejected at startup rather than silently mixed.

## Verified smoke response

`python scripts/smoke_api.py` exercised every endpoint with three real FD001 test
windows and wrote `artifacts/experiments/FD001_api_smoke.json`.

```json
{
  "status": "ok",
  "subset": "FD001",
  "model": "xgboost",
  "model_version": "v1.1.0",
  "n_features": 18,
  "sequence_length": 30,
  "conformal_levels": ["0.90", "0.95"]
}
```

Sample point predictions: `117.012`, `110.653`, `67.342` cycles. Intervals are symmetric
around each prediction using the conformal quantiles calibrated on held-out engines.

## Operational caveats

- The drift reference is built from local training windows at startup; if processed data
  is unavailable, `/health` reports `drift_monitor_available: false` and
  `/drift/evaluate` returns 503 while prediction endpoints continue to work.
- Conformal coverage is marginal under exchangeability. After a drift alert, treat
  intervals as diagnostics until the model is revalidated or retrained.
- Restart the process after promoting a new champion; the model context is cached.
