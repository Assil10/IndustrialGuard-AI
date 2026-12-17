# Environment inspection record

Recorded 2026-12-17 before implementation.

| Item | Observation | Decision |
|---|---|---|
| Working directory originally open | `C:\Users\21624\Desktop\deepfake_detection` (unrelated Git repo with uncommitted work) | Created separate `C:\Users\21624\Desktop\IndustrialGuard-AI`; untouched existing repo |
| Python | 3.11.8 (primary), 3.12.10 also installed | Use Python 3.11.8 |
| pip | 25.2 | Use `python -m pip` |
| Conda | Not installed | Use plain venv/system interpreter + `pip install -e .` |
| Node | v22.18.0 | Not required for backend/dashboard |
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4 GB, driver/CUDA UMD 13.4 | PyTorch CUDA available; use GPU for LSTM/GRU with conservative batch size |
| PyTorch | 2.8.0+cu126, `torch.cuda.is_available() == True` | Primary deep-learning runtime |
| TensorFlow | 2.19.0, no GPU devices exposed | Not used; PyTorch only |
| Preinstalled | numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, plotly, fastapi, uvicorn, pydantic, streamlit, mlflow, tensorboard, pytest, joblib, requests, tqdm, h5py, yaml | Reuse; add xgboost, river, httpx, nbformat, python-dotenv |
| Missing | xgboost, lightgbm, optuna, shap, evidently, river | Install xgboost + river; implement drift with SciPy (explicitly permitted) instead of Evidently |
| Disk | ~43 GB free on C: | Safe to store raw data, checkpoints, and small reports locally |
| Git | 2.37.3, user `Assil10` | New repo initialized with branch `main` |
| GitHub CLI | 2.105.0, authenticated as `Assil10`, scopes include `repo` | Created public remote `https://github.com/Assil10/IndustrialGuard-AI.git` |
| Web search tool | Returned HTTP 402 (unavailable) | Used GitHub API via authenticated `gh` to locate dataset mirror |

## Skills / integrations

OpenCode skills available in this session include `design`, `design-system`,
`frontend-design`, `ui-ux-pro-max`, `ui-styling`, `web-design-guidelines`,
`pdf`, `pptx-generator`, `slides`, `opencode`, and others. Relevant skills for this
project are UI/UX and design guidance for the dashboard and PDF/report generation for
documentation; they will be consulted when those stages begin.

No project-specific MCP servers were exposed beyond the Code Mode catalog. Drift and
monitoring are implemented with SciPy/River locally; no external hosted service is
required or assumed.
