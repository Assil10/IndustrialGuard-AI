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


def write_notebook(name: str, notebook: nbf.NotebookNode) -> Path:
    target = PROJECT_ROOT / "notebooks" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Build all available notebooks")
    args = parser.parse_args()
    targets = [("01_exploratory_analysis.ipynb", build_eda_notebook())]
    for name, notebook in targets:
        path = write_notebook(name, notebook)
        print(f"Wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
