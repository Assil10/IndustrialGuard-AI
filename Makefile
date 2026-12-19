.PHONY: help install download prepare train uncertainty drift retraining experiments smoke test api dashboard clean

PYTHON ?= python
SUBSET ?= FD001
SUBSETS ?= FD001 FD002 FD003 FD004
MODELS ?= rf xgb lstm gru

help:
	@echo "IndustrialGuard AI"
	@echo "  make install      Install Python dependencies and editable package"
	@echo "  make download     Download C-MAPSS subsets ($(SUBSETS))"
	@echo "  make prepare      Build processed windows for $(SUBSET)"
	@echo "  make train        Train models in MODELS ($(MODELS)) for $(SUBSET)"
	@echo "  make uncertainty  Run conformal calibration for $(SUBSET)"
	@echo "  make drift        Run drift diagnostics for $(SUBSET)"
	@echo "  make retraining   Run retraining decision flow for $(SUBSET)"
	@echo "  make experiments  Run reproducible local experiment workflow for $(SUBSET)"
	@echo "  make smoke        Run lightweight smoke checks"
	@echo "  make test         Run pytest suite"
	@echo "  make api          Start FastAPI service"
	@echo "  make dashboard    Start Streamlit dashboard"

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

download:
	$(PYTHON) scripts/download_data.py --subsets $(SUBSETS)

prepare:
	$(PYTHON) scripts/prepare_data.py --subset $(SUBSET)

train:
	$(PYTHON) scripts/train_models.py --subset $(SUBSET) --models $(MODELS)

uncertainty:
	$(PYTHON) scripts/run_uncertainty.py --subset $(SUBSET) --model xgboost

drift:
	$(PYTHON) scripts/run_drift.py --subset $(SUBSET) --model xgboost

retraining:
	$(PYTHON) scripts/run_retraining.py --subset $(SUBSET)

experiments:
	$(PYTHON) experiments/run_experiments.py --subset $(SUBSET)

smoke:
	$(PYTHON) scripts/run_pipeline_smoke.py --subsets FD001 FD002 FD003 FD004 --subset-for-api FD001

test:
	$(PYTHON) -m pytest -q

api:
	$(PYTHON) -m uvicorn industrialguard.api.main:app --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py --server.port 8501

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('artifacts/runtime')]]"
