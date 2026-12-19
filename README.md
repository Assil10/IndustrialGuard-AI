<div align="center">

# IndustrialGuard AI

![IndustrialGuard AI — uncertainty-aware predictive maintenance](docs/assets/turbofan-wind-tunnel.jpg)

**Uncertainty-Aware Predictive Maintenance with Drift Detection and Automated Retraining**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-65%20passed-2EA043)](#testing-and-verification)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research%20prototype-9E77ED)](#project-status)

</div>

IndustrialGuard AI is an end-to-end research platform for **remaining useful life (RUL) prediction** on the NASA C-MAPSS turbofan degradation benchmark. It combines classical machine learning and deep sequence models with **split conformal prediction**, **feature/dataset drift monitoring**, and a controlled **champion/challenger retraining workflow**.

The central question is simple: **can uncertainty-aware predictive maintenance remain reliable when operating conditions and sensor distributions change?**

This repository is a reproducible engineering prototype built around executed experiments. It is **not** a claim of real industrial deployment or production validation.

## Project status

| Area | Status |
|---|---|
| FD001 full pipeline | Complete |
| FD002–FD004 | Preprocessing and RF/XGBoost baselines |
| Models | Random Forest, XGBoost, LSTM, GRU |
| Uncertainty | Split conformal intervals at 90% and 95% nominal confidence |
| Drift monitoring | Feature drift, dataset shift, synthetic severe-shift scenarios, ADWIN |
| Retraining | Controlled champion/challenger promotion gates |
| Serving | FastAPI + Streamlit dashboard |
| Verification | 65 tests passing |

> **Scope note:** Headline results below come from FD001. FD002–FD004 currently include preprocessing and baseline results only; deep learning, conformal calibration, drift, and retraining are not claimed for those subsets.

## Table of contents

- [Why it matters](#why-it-matters)
- [Project scope](#project-scope)
- [System architecture](#system-architecture)
- [Results at a glance](#results-at-a-glance)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Run the experiments](#run-the-experiments)
- [Serve and monitor](#serve-and-monitor)
- [Documentation](#documentation)
- [Testing and verification](#testing-and-verification)
- [Limitations](#limitations)
- [Image credits](#image-credits)
- [License](#license)

## Why it matters

A predictive-maintenance model can look accurate in a notebook and still fail after deployment. In real operations, sensors drift, maintenance actions alter degradation trajectories, and operating conditions move away from the training distribution. A point estimate alone does not tell an operator whether to trust a prediction.

<div align="center">

| Ultra-high-bypass wind tunnel test | Turbofan in an aero-acoustic lab | Refan engine under altitude simulation |
|---|---|---|
| <img src="docs/assets/turbofan-wind-tunnel.jpg" alt="NASA ultra-high-bypass turbofan model in a wind tunnel" width="290"> | <img src="docs/assets/turbofan-test-cell.jpg" alt="Truck-mounted turbofan in NASA's Aero Acoustic Propulsion Laboratory" width="290"> | <img src="docs/assets/turbofan-lab.jpg" alt="NASA Refan turbofan engine in a propulsion systems laboratory" width="290"> |

</div>

IndustrialGuard AI addresses that gap by pairing predictions with calibrated uncertainty, monitoring for distribution change, and promoting retrained models only when they pass explicit quality gates.

## Project scope

The prototype covers the full experimental loop:

1. **Data preparation** — download and preprocess NASA C-MAPSS FD001–FD004 subsets.
2. **Model benchmarking** — train and evaluate Random Forest, XGBoost, LSTM, and GRU models.
3. **Uncertainty quantification** — generate split conformal prediction intervals.
4. **Drift analysis** — monitor sensor features, simulate dataset shifts, and detect change with ADWIN.
5. **Automated retraining** — evaluate challengers and promote only models that satisfy the gate criteria.
6. **Operational interfaces** — expose predictions through FastAPI and a seven-page Streamlit dashboard.
7. **Reproducibility** — persist metrics, figures, configuration, and documentation.

<div align="center">

| Degradation signal in FD001 sensors | Model benchmark on FD001 | Conformal interval coverage |
|---|---|---|
| <img src="docs/assets/eda-degradation-trends.png" alt="FD001 degradation trends across engine units" width="290"> | <img src="docs/assets/model-comparison.png" alt="FD001 model comparison chart" width="290"> | <img src="docs/assets/conformal-coverage.png" alt="Conformal prediction coverage comparison chart" width="290"> |

</div>

## System architecture

```text
NASA C-MAPSS raw data
        │
        ▼
Preprocessing & feature engineering
        │
        ├── RF / XGBoost / LSTM / GRU models
        │            │
        │            ▼
        │     RUL point predictions
        │            │
        │            ▼
        │     Split conformal intervals
        │            │
        │            ▼
        │     FastAPI prediction service
        │            │
        │            ▼
        │     Streamlit monitoring dashboard
        │
        ├── Drift detection (feature / dataset / ADWIN)
        │            │
        │            ▼
        │     Synthetic severe-shift experiments
        │
        └── Champion/challenger retraining
                     │
                     ▼
              Gated model promotion
```

The API exposes health, prediction, drift, and retraining endpoints. The dashboard consumes the same persisted artifacts and API contract, so the research results and the interface stay aligned.

## Results at a glance

All values below are **NASA C-MAPSS benchmark results** from executed experiments on **FD001**.

### RUL prediction

| Model | MAE (cycles) | NASA score |
|---|---:|---:|
| Random Forest | 11.827 | 8.021 |
| XGBoost | 10.647 | 3.024 |
| LSTM | 11.489 | 6.744 |
| GRU | **10.576** | 3.647 |

XGBoost achieves the strongest NASA score in this run, while GRU achieves the lowest MAE. The final promoted champion was **XGBoost v1.1.0** after the controlled retraining episode.

### Conformal uncertainty

| Nominal coverage | Empirical coverage | Mean interval width |
|---|---:|---:|
| 90% | 0.970 | 55.825 cycles |
| 95% | 0.980 | 66.568 cycles |

These intervals were conservative on the held-out calibration split. They are benchmark diagnostics, not guarantees for live industrial systems. The API loads version-bound calibrators from `artifacts/registry/versions/FD001/v1.1.0/` so inference cannot silently pair a new model with old quantiles.

### Drift and retraining

<div align="center">

| Severe-shift degradation | Retraining promotion gates |
|---|---|
| <img src="docs/assets/drift-scenarios.png" alt="Drift scenarios showing degradation under severe distribution shift" width="460"> | <img src="docs/assets/retraining-gates.png" alt="Retraining champion and challenger promotion gates" width="460"> |

</div>

- Severe synthetic shifts degraded MAE to **21.408–52.602 cycles**.
- ADWIN recorded a detection delay of **59 cycles** in the monitored scenario.
- Champion/challenger evaluation promoted **XGBoost v1.0.0 → v1.1.0**.

## Repository structure

```text
IndustrialGuard-AI/
├── configs/                        # YAML experiment and runtime configuration
│   └── monitoring.yaml             # Drift thresholds and simulation scenarios
├── dashboard/
│   └── app.py                      # Streamlit dashboard entrypoint
├── data/
│   ├── README.md                   # Dataset source and attribution
│   ├── external/                   # C-MAPSS subset metadata (raw data gitignored)
│   └── processed/                  # Generated preprocessing artifacts (gitignored)
├── artifacts/
│   ├── experiments/                # Committed JSON result summaries
│   ├── registry/                   # Champion registry, version manifests, calibration
│   └── runtime/                    # Local runtime state (gitignored)
├── docs/
│   ├── assets/                     # README images and selected result figures
│   ├── API.md                      # FastAPI endpoint reference
│   ├── ARCHITECTURE.md             # System architecture notes
│   ├── BASELINE_RESULTS.md         # Classical baseline results
│   ├── DASHBOARD.md                # Dashboard design and data contract
│   ├── DATASET_REPORT.md           # C-MAPSS subset report
│   ├── DEEP_RESULTS.md             # LSTM/GRU results
│   ├── DRIFT_MONITORING.md         # Drift methodology and results
│   ├── ENVIRONMENT.md              # Environment setup notes
│   ├── PREPROCESSING.md            # Feature engineering notes
│   ├── RESEARCH_REPORT.md          # Full experiment report and limitations
│   ├── RETRAINING.md               # Retraining workflow and gates
│   └── UNCERTAINTY.md              # Conformal prediction notes
├── experiments/
│   └── run_experiments.py          # Reproducible local workflow wrapper
├── models/                         # Trained model binaries (gitignored)
├── notebooks/                      # Exploratory notebooks
├── reports/
│   └── figures/                    # Selected committed documentation figures
├── scripts/                        # Executable experiment and validation scripts
├── src/
│   └── industrialguard/
│       ├── api/                    # FastAPI service
│       ├── dashboard/              # Dashboard helpers
│       ├── data/                   # Dataset acquisition and preprocessing
│       ├── evaluation/             # Metrics and reporting
│       ├── features/               # Feature engineering
│       ├── models/                 # Model training and inference
│       ├── monitoring/             # Drift detection
│       ├── retraining/             # Champion/challenger workflow
│       ├── uncertainty/            # Conformal prediction
│       └── utils/                  # Shared utilities
├── tests/                          # Automated test suite
├── workflow schemas/               # Workflow diagrams and notes
├── .env.example                    # Environment variable template
├── .gitignore                      # Excludes datasets, models, secrets, caches
├── LICENSE                         # MIT license
├── Makefile                        # Common development commands
├── pyproject.toml                  # Package metadata
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

Model binaries, raw datasets, runtime state, credentials, and caches are intentionally excluded from version control. See [`.gitignore`](.gitignore).

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/Assil10/IndustrialGuard-AI.git
cd IndustrialGuard-AI

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install -e .
```

### 2. Download the benchmark dataset

C-MAPSS data is distributed by NASA and is not committed to this repository.

```bash
python scripts/download_data.py --subsets FD001 FD002 FD003 FD004
```

See [`data/README.md`](data/README.md) for source and attribution details.

### 3. Run the smoke pipeline

```bash
python scripts/run_pipeline_smoke.py \
  --subsets FD001 FD002 FD003 FD004 \
  --subset-for-api FD001
```

Common shortcuts are also available through the [`Makefile`](Makefile):

```bash
make help
make install
make test
make experiments SUBSET=FD001
make smoke
```

## Run the experiments

```bash
# Preprocess C-MAPSS subsets
python scripts/prepare_data.py --subset FD001

# Train and evaluate baseline and deep models
python scripts/train_models.py --subset FD001

# Generate EDA and model artifacts
python scripts/run_eda.py --subset FD001

# Generate conformal uncertainty results
python scripts/run_uncertainty.py --subset FD001

# Run drift and retraining experiments
python scripts/run_drift.py --subset FD001
python scripts/run_retraining.py --subset FD001

# Check the API locally
python scripts/smoke_api.py
```

Exact arguments and defaults are documented in [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md) and [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

## Serve and monitor

### FastAPI service

```bash
python scripts/serve_api.py --reload
```

Interactive API documentation is available at `http://localhost:8000/docs`. Endpoint details are in [`docs/API.md`](docs/API.md).

### Streamlit dashboard

```bash
python scripts/serve_dashboard.py
```

The dashboard presents seven views: overview, EDA, predictions, uncertainty, drift, retraining, and system health. Its design and data contract are documented in [`docs/DASHBOARD.md`](docs/DASHBOARD.md).

## Documentation

| Document | Purpose |
|---|---|
| [Research Report](docs/RESEARCH_REPORT.md) | Full methodology, results, and limitations |
| [Environment Guide](docs/ENVIRONMENT.md) | Environment setup and package notes |
| [API Reference](docs/API.md) | FastAPI endpoints and request/response schemas |
| [Dashboard Guide](docs/DASHBOARD.md) | Interface views and data contract |
| [Architecture](docs/ARCHITECTURE.md) | System design and component boundaries |
| [Drift Monitoring](docs/DRIFT_MONITORING.md) | Feature drift, dataset shift, and ADWIN |
| [Retraining](docs/RETRAINING.md) | Champion/challenger gates and promotion history |
| [Uncertainty](docs/UNCERTAINTY.md) | Conformal prediction methodology |
| [Baseline Results](docs/BASELINE_RESULTS.md) | RF/XGBoost results across subsets |
| [Deep Results](docs/DEEP_RESULTS.md) | LSTM/GRU results |
| [Dataset Attribution](data/README.md) | C-MAPSS source and citation |

## Testing and verification

```bash
python -m pytest -q
```

The suite currently reports **65 passed** tests. One third-party Starlette deprecation warning is known and does not affect test results.

The complete pipeline smoke check has verified:

- preprocessing for FD001–FD004;
- API health and prediction behavior;
- FD001 artifact checks;
- champion model `xgboost v1.1.0`.

## Limitations

- Results are confined to the **NASA C-MAPSS turbofan benchmark** and do not constitute real industrial validation.
- FD002–FD004 include preprocessing and RF/XGBoost baselines only; deeper uncertainty, drift, and retraining experiments are not claimed for them.
- Severe drift scenarios are **synthetic stress tests** designed to probe failure modes, not observed field events.
- Conformal coverage is sensitive to exchangeability assumptions and calibration split quality.
- Model binaries and raw datasets are excluded from Git; running experiments requires the NASA data download.

## Image credits

- Photography from [NASA Glenn Research Center](https://www.nasa.gov/centers-and-facilities/glenn/) via the [NASA Image and Video Library](https://images.nasa.gov/), used under NASA's public-domain media terms:
  - [Ultra High Bypass Integrated System Test](https://images.nasa.gov/details/GRC-2015-C-04208) (`GRC-2015-C-04208`)
  - [Truck-Mounted Turbofan Engine in AAPL](https://images.nasa.gov/details/GRC-2014-C-04830) (`GRC-2014-C-04830`)
  - [Refan Engine in the Propulsion Systems Laboratory](https://images.nasa.gov/details/GRC-1974-C-03151) (`GRC-1974-C-03151`)
- Result charts are generated by this project from NASA C-MAPSS benchmark experiments and committed under [`reports/figures/`](reports/figures/).
- C-MAPSS dataset attribution is documented in [`data/README.md`](data/README.md).

## License

This project is released under the [MIT License](LICENSE). Dataset and third-party asset terms remain governed by their respective owners.
