# IndustrialGuard AI

**Uncertainty-Aware Predictive Maintenance with Drift Detection and Automated Retraining**

> Status: **Stage 10 — dashboard implemented.** A seven-page Streamlit console presents
> data provenance, models, uncertainty, drift, retraining, and service status directly
> from persisted artifacts. Final integration checks and research documentation follow.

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

## Architecture (planned / in progress)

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
api/           FastAPI routes, Pydantic schemas, service layer
dashboard/     Streamlit pages backed by persisted experiment artifacts
experiments/   Reproducible experiment definitions (A–F)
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

# 2. Download NASA C-MAPSS data (public mirror; see data/README.md)
python scripts/download_data.py --subsets FD001

# 3. Prepare processed windows and grouped splits
python scripts/prepare_data.py --subset FD001

# 4. Train and evaluate models
python scripts/train_models.py --subset FD001

# 5. Run experiments / start interfaces (after training)
python experiments/run_experiments.py
uvicorn api.main:app --reload
streamlit run dashboard/app.py
```

Full reproduction instructions, results, and limitations will be documented in
`docs/` and the final README once experiments have been executed.

## Data attribution

NASA C-MAPSS data courtesy of the NASA Ames Prognostics Center of Excellence. This
project redistributes no datasets in Git. See `data/README.md` for sources and citation.

## License

MIT for project code. Dataset terms are governed by NASA; see `data/README.md`.
