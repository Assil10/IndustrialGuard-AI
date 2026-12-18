"""Dashboard data-loader and Streamlit rendering tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from industrialguard.config import PROJECT_ROOT
from industrialguard.dashboard import data

SUBSET = "FD001"
PAGES = ["overview", "data_splits", "models", "uncertainty", "drift", "retraining", "service"]


def test_artifact_loaders_return_expected_shapes() -> None:
    models = data.load_models(SUBSET)
    conformal = data.load_conformal(SUBSET)
    scenarios = data.load_drift_scenarios(SUBSET)
    assert not models.empty
    assert {"random_forest", "xgboost", "lstm", "gru"}.issubset(set(models["model"]))
    assert models["test_nasa_score"].notna().all()
    assert len(conformal) == 2
    assert set(conformal["coverage"]) == {0.90, 0.95}
    assert not scenarios.empty
    assert "official_test_unshifted" in set(scenarios["scenario"])
    assert data.load_retraining(SUBSET)["gates"]["passed"] in (True, False)


def test_main_dashboard_renders_without_exceptions() -> None:
    runner = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=30)
    runner.run()
    assert not runner.exception, [str(error.value) for error in runner.exception]


@pytest.mark.parametrize("page", PAGES)
def test_each_dashboard_page_renders_without_exceptions(tmp_path: Path, page: str) -> None:
    script = tmp_path / f"render_{page}.py"
    script.write_text(
        "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(PROJECT_ROOT / 'src')!r})",
                "from industrialguard.dashboard.pages import " + page,
                f"{page}.render({SUBSET!r})",
            ]
        ),
        encoding="utf-8",
    )
    runner = AppTest.from_file(str(script), default_timeout=30)
    runner.run()
    assert not runner.exception, [str(error.value) for error in runner.exception]


def test_dashboard_never_declares_hardcoded_metrics() -> None:
    source_files = list((PROJECT_ROOT / "src" / "industrialguard" / "dashboard").rglob("*.py"))
    source = "\n".join(path.read_text(encoding="utf-8") for path in source_files)
    for forbidden in ("11.827", "10.647", "0.970", "43.501", "18694.266"):
        assert forbidden not in source
