# IndustrialGuard AI — Research Report

**Project:** Uncertainty-Aware Predictive Maintenance with Drift Detection and Automated Retraining  
**Dataset:** NASA C-MAPSS turbofan engine degradation (FD001–FD004)  
**Date:** 2026-12-19  
**Status:** Research prototype. Results are from executed local experiments on the public C-MAPSS benchmark. No real industrial deployment or external validation is claimed.

## 1. Objective

IndustrialGuard AI evaluates whether a remaining-useful-life (RUL) system can remain
operationally trustworthy when input distributions change. The platform combines:

- engine-grouped RUL prediction (classical and sequence deep learning);
- split conformal prediction for finite-sample marginal coverage;
- feature-drift and prediction-error monitoring with controlled synthetic shifts;
- a champion/challenger retraining workflow guarded by validation gates.

The central question is not only “which model has the lowest MAE?” but “when should the
system distrust its own predictions, and when is retraining justified?”

## 2. Data and leakage controls

Data source: NASA C-MAPSS (CMAPSSData) via a public mirror; raw files are downloaded
locally and are not committed to Git. See `data/README.md` for attribution.

### FD001 preprocessing (primary research subset)

| Item | Value |
|---|---:|
| Train rows | 20,631 |
| Test rows | 13,096 |
| Train engines | 100 |
| Test engines | 100 |
| RUL cap | 125 cycles |
| Sequence length / stride | 30 / 1 |
| Selected features | 18 (3 settings + 15 sensors) |
| Dropped constant sensors | `s1, s5, s10, s16, s18, s19` |
| Train windows | 12,071 |
| Calibration windows | 2,388 |
| Validation windows | 3,272 |
| Test windows (last window per engine) | 100 |

Leakage controls (implemented in `src/industrialguard/data/`):

- Engine-grouped splits are created before windowing; no engine appears in more than one
  of train/calibration/validation.
- The standard scaler is fit on training engines only.
- Constant/near-constant sensors are detected on training engines only.
- Official NASA test RUL labels are used only for final evaluation.
- Conformal calibration uses a disjoint calibration engine set.
- Retraining gate evaluation uses validation engines that are not used to fit the
  champion or the challenger.

## 3. RUL model results

Metric definitions: MAE/RMSE in cycles; NASA/CMAPSS asymmetric score penalizes late
predictions more than early predictions (`exp(-e/13)-1` for early, `exp(e/10)-1` for
late). Lower is better for MAE/RMSE/NASA.

### FD001 — full model comparison (official test, 100 engines)

| Model | MAE | RMSE | NASA score | Bias | R² |
|---|---:|---:|---:|---:|---:|
| Random Forest | 11.827 | 16.560 | 8.021 | +5.609 | 0.829 |
| XGBoost | 10.647 | 13.501 | 3.024 | +3.498 | 0.886 |
| LSTM | 11.489 | 15.776 | 6.744 | +3.020 | 0.845 |
| GRU | 10.576 | 14.256 | 3.647 | +1.794 | 0.873 |

**Observation (FD001):** XGBoost has the best NASA score (3.024), while GRU has the
lowest MAE (10.576) and smallest absolute bias (+1.794). XGBoost remains the selected
champion under the NASA score. Historical metrics are retained without recalculation.
Deep models were trained as compact baselines
(checkpointed, seeded) rather than heavily tuned production models.

### FD002–FD004 — baseline comparison (RF/XGBoost)

| Subset | Model | MAE | RMSE | NASA score | Bias | R² | Test engines |
|---|---|---:|---:|---:|---:|---:|---:|
| FD002 | Random Forest | 13.642 | 17.458 | 6.744 | -0.149 | 0.835 | 259 |
| FD002 | XGBoost | 12.944 | 16.625 | 5.261 | -0.577 | 0.850 | 259 |
| FD003 | Random Forest | 12.700 | 17.333 | 10.044 | +6.498 | 0.804 | 100 |
| FD003 | XGBoost | 11.025 | 15.655 | 6.455 | +4.708 | 0.840 | 100 |
| FD004 | Random Forest | 14.959 | 19.401 | 10.814 | +1.910 | 0.796 | 248 |
| FD004 | XGBoost | 13.266 | 17.740 | 8.616 | +1.400 | 0.830 | 248 |

FD002/FD004 are harder multi-condition/multi-fault subsets; the higher errors are
expected. Deep models, conformal calibration, drift, and retraining were executed end to
end for FD001 (primary subset) and are designed to run for other subsets when their
corresponding model artifacts are produced.

## 4. Uncertainty quantification (FD001, XGBoost)

Method: split conformal prediction over absolute residuals on the disjoint calibration
engine set (`n=2,388`). Intervals are symmetric around point predictions and clipped at
zero.

| Nominal coverage | Empirical coverage | Mean width (cycles) | Median width | Calibration quantile |
|---:|---:|---:|---:|---:|
| 90% | 0.970 | 55.825 | 58.562 | 29.281 |
| 95% | 0.980 | 66.568 | 70.664 | 35.332 |

### Interpretation and assumptions

- The guarantee is **marginal** (average over the test exchangeable distribution), not
  conditional on a specific engine or operating condition.
- Empirical coverage above nominal is conservative for this test sample; it is not a
  promise of identical behavior under arbitrary drift.
- A deep LSTM ensemble (3 seeds) was also evaluated as a **heuristic** dispersion signal
  (mean dispersion 4.725 cycles). Ensemble spread is reported but is not a calibrated
  coverage guarantee and is much narrower than conformal width.

## 5. Drift monitoring (FD001)

Reference: training-engine windows only. Current batches: official test windows and
controlled synthetic shift scenarios. Methods: Kolmogorov–Smirnov test (BH-adjusted
p-values), Population Stability Index (PSI), standardized mean shift, and ADWIN on
absolute prediction errors.

### Baseline (official test, unshifted)

| Measure | Value |
|---|---:|
| MAE / NASA | 10.647 / 3.024 |
| 90% empirical coverage | 0.97 |
| Drifted features | 1 / 36 (mean/std engineered features) |
| Max PSI | 0.312 |
| Batch drift detected | Yes (marginal feature drift; not a claim of predictive degradation) |

### Severe synthetic shift scenarios

| Scenario | MAE | NASA score | 90% coverage | Drifted features | Max PSI |
|---|---:|---:|---:|---:|---:|
| Gaussian noise | 21.408 | 15.035 | 0.71 | high | — |
| Mean shift | 43.501 | 135.874 | 0.33 | high | — |
| Sensor dropout | 52.602 | 18,694.266 | 0.35 | high | — |
| Mixed severe | 24.604 | 20.519 | 0.67 | 30 / 36 | 12.432 |

The extreme NASA score for sensor dropout reflects the asymmetric late-prediction
penalty under catastrophic input corruption; it is a stress signal, not a normal operating
metric.

### ADWIN error-change detection

A stream of 100 unshifted test absolute errors followed by 100 mixed-severe errors:

| Measure | Value |
|---|---:|
| Observations | 200 |
| Detections | 1 |
| Transition index | 100 |
| First detection index | 159 |
| Detection delay | 59 observations |
| Mean abs. error before / after | 10.647 / 24.604 |
| Relative change | +131.1% |

**Important:** synthetic shifts are controlled diagnostics. They demonstrate that the
monitoring stack reacts to distribution/error changes; they are not evidence from a
deployed industrial fleet.

## 6. Champion/challenger retraining (FD001)

The retraining pipeline is triggered by drift evidence but requires labeled data and
validation gates before promotion.

### Episode

| Item | Value |
|---|---|
| Champion before | XGBoost `v1.0.0` |
| Trigger | drift alert + 5 newly labeled engines + 898 rows + cooldown satisfied |
| New labeled (simulated) | 5 validation engines, 898 windows (seeded selection) |
| Gate set (untouched) | 15 validation engines, 2,374 windows |
| Calibration | 2,388 calibration windows (disjoint) |

### Gate comparison (gate set)

| Metric | Champion v1.0.0 | Challenger v1.1.0 | Relative change |
|---|---:|---:|---:|
| MAE | 11.141 | 11.233 | +0.82% |
| RMSE | 15.570 | 15.504 | -0.43% |
| NASA score | 6.424 | 6.037 | -6.03% |
| 90% coverage | 0.912 | 0.912 | 0.00% |

**Decision:** promoted to `v1.1.0` (all gates passed and explicit approval provided).
Guardrails: MAE/RMSE/NASA non-inferiority limits, minimum coverage, minimum gate engines,
primary-improvement requirement, approval required, rollback-on-failure record, cooldown.

The “new labeled data” is a leakage-safe simulation using held-out C-MAPSS validation
engines; it is not a real maintenance feedback loop.

## 7. API and dashboard

### FastAPI (`scripts/serve_api.py`)

Local-only service (default `127.0.0.1:8000`) exposing:

- `GET /health`, `GET /model/info`
- `POST /predict`, `POST /predict/window` (point RUL + conformal intervals)
- `GET /drift/status`, `POST /drift/evaluate`
- `GET /retraining/status`

A smoke test (`scripts/smoke_api.py`) executed all endpoints against real FD001 windows
and recorded `artifacts/experiments/FD001_api_smoke.json`.

### Streamlit dashboard (`dashboard/app.py`)

Seven pages backed by persisted artifacts (no hardcoded metrics): Mission control, Data
and splits, Models, Uncertainty, Drift watch, Retraining, Service/reproduction. Missing
artifacts render explicit empty states with the generating command.

## 8. Testing and reproducibility

Automated tests (pytest): data, features, models, uncertainty, drift, retraining, API,
dashboard rendering, and end-to-end artifact/service integration. All tests pass locally.

Key reproduction commands:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts/download_data.py --subsets FD001 FD002 FD003 FD004
python scripts/run_eda.py --subsets FD001 FD002 FD003 FD004
python scripts/prepare_data.py --all
python scripts/train_models.py --subset FD001 --models rf xgb lstm gru
python scripts/run_uncertainty.py --subset FD001 --model xgboost --ensemble
python scripts/run_drift.py --subset FD001 --model xgboost
python scripts/run_retraining.py --subset FD001 --approve
python scripts/smoke_api.py
python scripts/run_pipeline_smoke.py
python -m pytest -q
python scripts/serve_api.py
streamlit run dashboard/app.py
```

## 9. Limitations

- **No real industrial validation.** All evidence is from NASA C-MAPSS simulation data.
- **Synthetic drift only.** Shift scenarios are injected mathematically; real sensor drift
  can be correlated, nonlinear, and context-dependent.
- **Marginal conformal coverage.** Coverage is not conditional; it can degrade under
  distribution shift (as shown by severe-shift scenarios).
- **Simulated retraining labels.** “New labeled engines” are held-out C-MAPSS validation
  engines, not post-deployment maintenance outcomes.
- **Primary subset depth.** FD001 has the full deep/uncertainty/drift/retraining chain;
  FD002–FD004 currently have preprocessing and RF/XGBoost baselines.
- **No external publishing performed.** Hugging Face or other external model/dataset
  publication requires explicit authorization and was not done.
- **Local security posture.** API/dashboard have no authentication and are intended for
  local research use only.

## 10. Artifact map

| Area | Location |
|---|---|
| Configs | `configs/*.yaml` |
| Raw/processed data | `data/raw/`, `data/processed/` (gitignored) |
| Metrics/predictions | `artifacts/experiments/*` (small JSON/CSV committed) |
| Registry | `artifacts/registry/models.json`, `retraining_history.json` |
| Figures | `reports/figures/*.png` (selected committed) |
| Models | `models/` (gitignored binaries) |
| API smoke | `artifacts/experiments/FD001_api_smoke.json` |
| Pipeline smoke | `artifacts/experiments/pipeline_smoke.json` |
| Docs | `docs/` |
| Tests | `tests/` |
