"""Generate reproducible Jupyter notebooks from project modules.

Notebooks are thin, readable interfaces over the same reusable code used by scripts
and experiments. This avoids duplicated preprocessing logic.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import PROJECT_ROOT  # noqa: E402


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build_eda_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 01 — NASA C-MAPSS Exploratory Analysis

This notebook uses `industrialguard.data` to parse raw C-MAPSS files, generate capped
RUL labels, and reproduce the EDA artifacts written by `scripts/run_eda.py`.

Data is never committed to Git. Run `python scripts/download_data.py` first.
"""
        ),
        code(
            """
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / "src"))

import matplotlib.pyplot as plt
from IPython.display import display

from industrialguard.config import load_config, PROJECT_ROOT
from industrialguard.data.parser import load_subset, engine_summary
from industrialguard.data.labels import add_rul_column
from industrialguard.data.eda import generate_eda_report
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
CAP = config.get_nested("labels.cap")
tables = load_subset(SUBSET, raw_dir=config.path("paths.raw_dir"))
print({name: frame.shape for name, frame in tables.items()})
"""
        ),
        code(
            """
train = add_rul_column(tables["train"], cap=CAP, capped=True)
display(train.head())
display(engine_summary(train).describe())
"""
        ),
        code(
            """
report = generate_eda_report(tables, subset=SUBSET, cap=CAP)
for key in ["n_rows", "n_engines", "rul", "constant_sensors"]:
    print(key, report[key])
"""
        ),
        code(
            """
fig_dir = config.path("paths.artifacts_dir") / "experiments"
for path in sorted(fig_dir.glob(f"eda_{SUBSET.lower()}_*.png")):
    print(path.relative_to(PROJECT_ROOT))
    display(plt.imread(path))
"""
        ),
        markdown(
            """
## Interpretation notes

- Capped RUL labels follow the conventional C-MAPSS methodology.
- Constant sensors are identified from training engines only.
- Sensor/cycle correlations indicate degradation trends but do not imply causality.
- Operating-condition variation in FD002/FD004 motivates drift monitoring experiments.
"""
        ),
    ]
    return nb


def build_preprocessing_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 02 — Preprocessing and leakage-free splits

This notebook inspects artifacts produced by `scripts/prepare_data.py`. Scaling is fit
only on training engines; calibration and test engines remain unseen during fitting.
"""
        ),
        code(
            """
from pathlib import Path
import sys
sys.path.insert(0, str(Path.cwd() / "src"))

import numpy as np
from IPython.display import display

from industrialguard.config import load_config
from industrialguard.data.pipeline import load_prepared, processed_frame
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
prepared = load_prepared(SUBSET)
summary = prepared["summary"]
print("Features:", summary["feature_columns"])
print("Dropped sensors:", summary["dropped_sensors"])
print("Window shapes:", summary["window_shapes"])
"""
        ),
        code(
            """
manifest = __import__("json").loads(open(summary["split_manifest"], encoding="utf-8").read())
print({name: ids[:5] for name, ids in manifest["engine_ids"].items()})
train_ids = set(manifest["engine_ids"]["train"])
cal_ids = set(manifest["engine_ids"]["calibration"])
val_ids = set(manifest["engine_ids"]["validation"])
assert train_ids.isdisjoint(cal_ids) and train_ids.isdisjoint(val_ids)
print("Engine-level splits are disjoint.")
"""
        ),
        code(
            """
scaled_train = processed_frame(SUBSET, "train")
display(scaled_train[summary["feature_columns"]].describe().T.head())
X_train = prepared["X_train"]
print("X_train mean/std over all scaled values:", float(X_train.mean()), float(X_train.std()))
"""
        ),
        markdown(
            """
Only training engines determine the dropped sensors and scaler statistics. Short test
trajectories are left-padded with their earliest observation; the padding count is
recorded in each split's metadata CSV.
"""
        ),
    ]
    return nb


def build_baseline_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 03 — Baseline RUL models

Loads persisted Random Forest and XGBoost evaluation artifacts. Metrics are computed on
official test engines (one final-cycle window per engine) with capped RUL labels.
"""
        ),
        code(
            """
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path.cwd() / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from industrialguard.config import load_config, PROJECT_ROOT
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
comparison_path = PROJECT_ROOT / "artifacts" / "experiments" / f"{SUBSET}_all_models.json"
if not comparison_path.exists():
    comparison_path = PROJECT_ROOT / "artifacts" / "experiments" / f"{SUBSET}_baseline_comparison.json"
comparison = json.loads(comparison_path.read_text(encoding="utf-8"))

rows = []
for name, record in comparison["models"].items():
    rows.append({"model": name, **record["test_metrics"]})
display(pd.DataFrame(rows).set_index("model").round(3))
"""
        ),
        code(
            """
for name in comparison["models"]:
    per_engine = pd.read_csv(
        PROJECT_ROOT / "artifacts" / "experiments" / f"{SUBSET}_{name}_per_engine.csv"
    )
    print(name, "worst engines by MAE:")
    display(per_engine.sort_values("mae", ascending=False).head(5).round(3))
"""
        ),
        code(
            """
fig_path = PROJECT_ROOT / "reports" / "figures" / f"{SUBSET.lower()}_all_models_comparison.png"
print(fig_path.relative_to(PROJECT_ROOT))
display(plt.imread(fig_path))
"""
        ),
        markdown(
            """
Do not select a model from a single metric. Compare MAE, RMSE, the asymmetric NASA
score, bias, and the error distribution together. Early-stopped XGBoost typically
offers a better accuracy/inference-cost trade-off than a large Random Forest here.
"""
        ),
    ]
    return nb


def build_uncertainty_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 04 — Conformal uncertainty

Split conformal intervals are calibrated on engines disjoint from training and test.
Coverage is marginal and assumes exchangeability; it is not a guarantee under drift.
"""
        ),
        code(
            """
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path.cwd() / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from industrialguard.config import load_config, PROJECT_ROOT
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
experiment_dir = PROJECT_ROOT / "artifacts" / "experiments"
conformal = json.loads((experiment_dir / f"{SUBSET}_conformal.json").read_text(encoding="utf-8"))

rows = []
for key, payload in conformal["results"].items():
    rows.append({"coverage": key, **payload["test"]})
display(pd.DataFrame(rows).set_index("coverage").round(3))
"""
        ),
        code(
            """
intervals = pd.read_csv(experiment_dir / f"{SUBSET}_conformal_intervals.csv")
display(intervals.head(10).round(2))
condition = pd.read_csv(experiment_dir / f"{SUBSET}_coverage_by_condition_0.90.csv")
display(condition.round(3))
"""
        ),
        code(
            """
figures = PROJECT_ROOT / "reports" / "figures"
display(plt.imread(figures / f"{SUBSET.lower()}_conformal_intervals.png"))
display(plt.imread(figures / f"{SUBSET.lower()}_conformal_coverage.png"))
"""
        ),
        markdown(
            """
Ensemble dispersion is reported separately as a heuristic; it does not provide a
coverage guarantee. Compare it with conformal width only as a diagnostic, not as an
equivalent uncertainty measure.
"""
        ),
    ]
    return nb


def build_drift_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 05 — Drift monitoring and simulation

Reference distributions are frozen on training engines. Controlled sensor shifts are
applied to held-out test windows to study how marginal drift metrics, error, and
conformal coverage respond. All shifts are synthetic.
"""
        ),
        code(
            """
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path.cwd() / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from industrialguard.config import load_config, PROJECT_ROOT
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
experiment_dir = PROJECT_ROOT / "artifacts" / "experiments"
report = json.loads((experiment_dir / f"{SUBSET}_drift_report.json").read_text(encoding="utf-8"))
scenarios = pd.read_csv(experiment_dir / f"{SUBSET}_drift_scenarios.csv")
display(scenarios.round(3).set_index("scenario"))
"""
        ),
        code(
            """
tests = pd.read_csv(experiment_dir / f"{SUBSET}_drift_feature_tests.csv")
display(tests.sort_values("psi", ascending=False).head(10).round(3))
"""
        ),
        code(
            """
print("ADWIN:", {k: report["adwin"][k] for k in ("first_detection_index", "transition_index", "detection_delay", "mean_before", "mean_after", "relative_change")})
fig_path = PROJECT_ROOT / "reports" / "figures" / f"{SUBSET.lower()}_drift_scenarios.png"
display(plt.imread(fig_path))
"""
        ),
        markdown(
            """
A flag from a marginal drift test does not prove performance loss, and stable feature
distributions do not guarantee coverage. Use feature drift, error monitoring, and
interval coverage together before triggering retraining.
"""
        ),
    ]
    return nb


def build_retraining_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        markdown(
            """
# 06 — Champion/challenger retraining

A drift alert opens a retraining episode only when enough newly labeled engines exist.
The challenger is fitted on a simulated new subset of validation engines; the remaining
validation engines are untouched and form the gate set.
"""
        ),
        code(
            """
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path.cwd() / "src"))

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from industrialguard.config import load_config, PROJECT_ROOT
"""
        ),
        code(
            """
config = load_config("data")
SUBSET = config.get_nested("dataset.primary_subset")
experiment_dir = PROJECT_ROOT / "artifacts" / "experiments"
record = json.loads((experiment_dir / f"{SUBSET}_retraining.json").read_text(encoding="utf-8"))
print("Decision:", record["decision"], "| Action:", record["action"])
print("Trigger:", record["trigger"])
"""
        ),
        code(
            """
comparison = pd.DataFrame([
    {"model": "champion", **record["champion_evaluation"]["metrics"], "coverage_90": record["champion_evaluation"]["coverage"]},
    {"model": "challenger", **record["challenger_evaluation"]["metrics"], "coverage_90": record["challenger_evaluation"]["coverage"]},
]).set_index("model")
display(comparison.round(3))

gates = pd.DataFrame([
    {"gate": name, **payload} for name, payload in record["gates"]["gates"].items()
]).set_index("gate")
display(gates)
"""
        ),
        code(
            """
registry = json.loads((PROJECT_ROOT / "artifacts" / "registry" / "models.json").read_text(encoding="utf-8"))
display(registry["models"][SUBSET]["champion"])
fig_path = PROJECT_ROOT / "reports" / "figures" / f"{SUBSET.lower()}_retraining_gates.png"
if fig_path.exists():
    display(plt.imread(fig_path))
"""
        ),
        markdown(
            """
Promotion requires both passing validation gates and explicit operator approval.
Gate failures retain the champion and log the rejected candidate for audit.
"""
        ),
    ]
    return nb


def write_notebook(name: str, notebook: nbf.NotebookNode) -> Path:
    target = PROJECT_ROOT / "notebooks" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Build all available notebooks")
    args = parser.parse_args()
    targets = [
        ("01_exploratory_analysis.ipynb", build_eda_notebook()),
        ("02_preprocessing.ipynb", build_preprocessing_notebook()),
        ("03_baseline_models.ipynb", build_baseline_notebook()),
        ("04_uncertainty.ipynb", build_uncertainty_notebook()),
        ("05_drift_monitoring.ipynb", build_drift_notebook()),
        ("06_retraining.ipynb", build_retraining_notebook()),
    ]
    for name, notebook in targets:
        path = write_notebook(name, notebook)
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
