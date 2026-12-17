.PHONY: help install download prepare train experiments test api dashboard clean

PYTHON ?= python
SUBSET ?= FD001
SUBSETS ?= FD001 FD002 FD003 FD004

help:
	@echo "IndustrialGuard AI"
	@echo "  make install      Install Python dependencies and editable package"
	@echo "  make download     Download C-MAPSS subsets ($(SUBSETS))"
	@echo "  make prepare      Build processed windows for $(SUBSET)"
	@echo "  make train        Train baseline + deep models for $(SUBSET)"
	@echo "  make experiments  Run Experiments A-F"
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
	$(PYTHON) scripts/train_models.py --subset $(SUBSET)

experiments:
	$(PYTHON) experiments/run_experiments.py

test:
	$(PYTHON) -m pytest

api:
	$(PYTHON) -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py --server.port 8501

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('.pytest_cache'), pathlib.Path('artifacts/runtime')]]"
