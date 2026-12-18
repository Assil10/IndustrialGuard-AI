# IndustrialGuard AI

**Uncertainty-Aware Predictive Maintenance with Drift Detection and Automated Retraining**

> Status: **Milestone 12 complete — research prototype documented.** The FD001 end-to-end
> pipeline (data, models, conformal uncertainty, drift monitoring, retraining, API,
> dashboard, tests) is implemented and documented. Results are benchmark experiments only;
> no real industrial validation is claimed.

## Abstract

IndustrialGuard AI is an end-to-end research platform for remaining useful life (RUL)
prediction on the NASA C-MAPSS turbofan degradation dataset. It combines classical and
deep sequence models with split conformal prediction, feature/dataset drift monitoring,
and a controlled champion/challenger retraining workflow. The project is designed to
investigate the question: *can uncertainty-aware predictive maintenance systems remain
reliable when operating conditions and sensor distributions change?*

All reported metrics are generated from executed experiments; no synthetic or hardcoded
operational statistics are presented as results.

## Research scope

- **RUL prediction:** Random Forest, XGBoost, LSTM, GRU; engine-grouped splits.
- **Uncertainty:** split conformal intervals (90%, 95%) on a disjoint engine-level
  calibration split; optional deep-ensemble dispersion as a non-guaranteed heuristic.
- **Drift:** KS test, Population Stability Index, Wasserstein distance, and ADWIN-style
  rate monitoring with controlled, clearly simulated distribution shifts.
- **Retraining:** drift alerts flag predictions, but retraining requires labeled data;
  candidates pass explicit validation gates before promotion, with rollback support.
- **Interfaces:** FastAPI service and a dark industrial Streamlit dashboard.

## Results snapshot (FD001, official test)

| Model | MAE | RMSE | NASA score | Bias |
|---|---:|---:|---:|---:|
| Random Forest | 11.827 | 16.560 | 8.021 | +5.609 |
| XGBoost | 10.647 | 13.501 | 3.024 | +3.498 |
| LSTM | 11.489 | 15.776 | 6.744 | +3.020 |
| GRU | 10.576 | 14.256 | 3.647 | +1.794 |

Conformal (XGBoost, split calibration): 90% nominal -> 0.970 empirical coverage (mean width 55.83 cycles); 95% nominal -> 0.980 (66.57 cycles). Coverage is marginal under exchangeability.

Drift/retraining: synthetic severe shifts degraded MAE to 21.4–52.6 and dropped 90% coverage to 0.33–0.71; ADWIN detected the injected error change after 59 observations. A champion/challenger retraining episode promoted XGBoost `v1.0.0 -> v1.1.0` after passing validation gates on an untouched gate set (with approval required).

Cross-subset baselines (RF/XGBoost) are also committed for FD002–FD004. See [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) for the full report and limitations.

## Architecture

```
configs/                 Centralized YAML configuration
data/raw, data/processed Local datasets (gitignored)
src/industrialguard/
  data/        Download, parsing, RUL labels, grouped splits, windowing
  features/    Scalers fitted on training engines only
  models/      sklearn / XGBoost and PyTorch sequence models + training loops
  uncertainty/ Split conformal prediction and ensembles
  monitoring/  Drift statistics, simulation, history store
  retraining/  Model registry, gates, champion/challenger workflow
  evaluation/  Metrics, experiment runners, report generation
  api/         FastAPI routes, Pydantic schemas, service layer
  dashboard/   Streamlit data loaders, theme, pages
dashboard/     Streamlit entrypoint
scripts/       CLI entry points for the complete pipeline
tests/         Unit and integration tests
artifacts/     Runtime state and experiment results (small JSON/CSV committed)
models/        Model binaries (gitignored)
```

## Quick start

```powershell
# 1. Install
python -m pip install -r requirements.txt
python -m pip install -e .

# 2. Download + prepare
python scripts/download_data.py --subsets FD001 FD002 FD003 FD004
python scripts/run_eda.py --subsets FD001 FD002 FD003 FD004
python scripts/prepare_data.py --all

# 3. Train / evaluate
python scripts/train_models.py --subset FD001 --models rf xgb lstm gru
python scripts/run_uncertainty.py --subset FD001 --model xgboost --ensemble
python scripts/run_drift.py --subset FD001 --model xgboost
python scripts/run_retraining.py --subset FD001 --approve

# 4. Verify / serve
python scripts/smoke_api.py
python scripts/run_pipeline_smoke.py
python -m pytest -q
python scripts/serve_api.py --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py
```

## Documentation

- [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) — full results and limitations
- [`docs/DRIFT_MONITORING.md`](docs/DRIFT_MONITORING.md) — drift/ADWIN methodology
- [`docs/RETRAINING.md`](docs/RETRAINING.md) — champion/challenger gates
- [`docs/API.md`](docs/API.md) — FastAPI contract
- [`docs/DASHBOARD.md`](docs/DASHBOARD.md) — dashboard design and data contract
- `data/README.md` — dataset source and attribution

## Data attribution

NASA C-MAPSS data courtesy of the NASA Ames Prognostics Center of Excellence. This
project redistributes no datasets in Git. See `data/README.md` for sources and citation.

## License

MIT for project code. Dataset terms are governed by NASA; see `data/README.md`.
