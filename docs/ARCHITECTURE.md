# IndustrialGuard AI — architecture

## Design principles

1. **Leakage-free by construction.** Scalers, calibration scores, and model fitting use
   only engines assigned to the training/calibration splits. Test engines are held out
   at the engine level and never influence preprocessing.
2. **Artifact-driven integration.** The API and dashboard read the same small JSON/CSV
   artifacts written by experiment scripts. No interface invents statistics.
3. **Safe automation.** Drift alerts never directly authorize retraining. A retraining
   candidate requires labeled data and must pass explicit validation gates.
4. **Reproducibility.** All randomness is seeded; configurations are centralized in
   `configs/`; complete experiment definitions live in `experiments/`.

## Data flow

```
NASA C-MAPSS .txt (public mirror)
        │ scripts/download_data.py
        ▼
data/raw/ (gitignored)
        │ src/industrialguard/data/parser.py
        ▼
long-form DataFrame [engine_id, cycle, settings, s1..s21]
        │ labels.py → grouped splits.py → features/scaling.py → windows.py
        ▼
data/processed/ (gitignored) + artifacts/experiments/split_manifest.json
        │
        ├── models/ (RF, XGBoost, LSTM, GRU) ──▶ metrics.json
        ├── uncertainty/conformal.py ────────▶ intervals.json
        ├── monitoring/drift.py ──────────────▶ drift_reports.json
        └── retraining/pipeline.py ───────────▶ registry.json + history
                        │
                        ▼
             FastAPI  ◀── shared artifacts ──▶  Streamlit
```

## Module responsibilities

| Package | Responsibility |
|---|---|
| `src/industrialguard/data` | Downloading, parsing, RUL labels, engine-grouped splits, windowing |
| `src/industrialguard/features` | Scalers fitted on training engines only |
| `src/industrialguard/models` | Model wrappers, PyTorch datasets, training/checkpointing |
| `src/industrialguard/uncertainty` | Split conformal intervals and optional ensembles |
| `src/industrialguard/monitoring` | Feature/dataset drift statistics, simulation, history |
| `src/industrialguard/retraining` | Registry, validation gates, champion/challenger workflow |
| `src/industrialguard/evaluation` | Metrics, experiment orchestration, report builders |
| `api` | HTTP interface with Pydantic schemas and a thin service layer |
| `dashboard` | Streamlit pages reading persisted artifacts |
| `experiments` | Reproducible Experiment A–F definitions |

## Split contract

For each subset, engines are assigned to `train`, `calibration`, and `test` before any
windowing. The split manifest is persisted and reused by every model and experiment.
Conformal calibration scores are computed only on the calibration engines. NASA scoring
and coverage are reported on the official test engines only.

## Limitations of the simulated environment

C-MAPSS is a simulator. Drift scenarios are controlled transformations of held-out
sensor windows and are labeled as **simulations**, not real factory deployment data.
Performance degradation is measured only where true RUL labels exist.
