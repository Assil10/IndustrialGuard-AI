"""Deep ensembles as a heuristic uncertainty signal.

Ensemble dispersion is **not** a conformal coverage guarantee. It is reported alongside
split conformal intervals to distinguish aleatoric/epistemic spread from calibrated
marginal coverage.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import Config, load_config, resolve_path
from ..evaluation.metrics import regression_metrics
from ..logging_utils import get_logger
from ..models.torch_models import build_torch_model
from ..utils.io import utc_now, write_json

logger = get_logger("industrialguard.uncertainty.ensemble")


class DeepEnsemble:
    """Independently seeded recurrent models with mean/std predictions."""

    def __init__(
        self,
        *,
        subset: str,
        base_model: str = "lstm",
        n_members: int = 3,
        seeds: list[int] | None = None,
        training_config: Config | None = None,
    ):
        if base_model not in {"lstm", "gru"}:
            raise ValueError("Deep ensembles currently support lstm or gru")
        self.subset = subset.upper()
        self.base_model = base_model
        self.n_members = int(n_members)
        self.seeds = seeds or [101 + 100 * i for i in range(self.n_members)]
        self.train_cfg = training_config or load_config("training")
        self.members: list[Any] = []
        self.member_predictions: dict[str, np.ndarray] = {}
        self.cal_pred: np.ndarray | None = None
        self.test_pred: np.ndarray | None = None
        self.cal_std: np.ndarray | None = None
        self.test_std: np.ndarray | None = None
        self.summary: dict[str, Any] = {}

    def fit(self, prepared: dict) -> dict:
        """Train all members and cache calibration/test predictions."""
        params = dict(self.train_cfg.get_nested(f"models.{self.base_model}", {}) or {})
        params.pop("enabled", None)
        params.setdefault("device", self.train_cfg.get_nested("runtime.device", "auto"))
        cal_preds: list[np.ndarray] = []
        test_preds: list[np.ndarray] = []

        for index, seed in enumerate(self.seeds[: self.n_members], start=1):
            member_params = dict(params)
            member_params["seed"] = int(seed)
            model = build_torch_model(
                self.base_model,
                member_params,
                input_size=prepared["X_train"].shape[2],
            )
            logger.info("Training ensemble member %d/%d seed=%d", index, self.n_members, seed)
            model.fit(
                prepared["X_train"],
                prepared["y_train"],
                X_val=prepared["X_validation"],
                y_val=prepared["y_validation"],
                batch_size=int(member_params.get("batch_size", 256)),
                max_epochs=int(member_params.get("max_epochs", 40)),
                patience=int(member_params.get("patience", 6)),
                grad_clip=float(member_params.get("grad_clip", 1.0)),
                checkpoint_path=resolve_path("models/checkpoints")
                / f"{self.subset}_ensemble_{self.base_model}_{seed}.pt",
            )
            member_cal = np.clip(model.predict(prepared["X_calibration"]), 0.0, None)
            member_test = np.clip(model.predict(prepared["X_test"]), 0.0, None)
            cal_preds.append(member_cal)
            test_preds.append(member_test)
            self.members.append(model)

        self.member_predictions = {
            "calibration": np.stack(cal_preds),
            "test": np.stack(test_preds),
        }
        self.cal_pred = np.mean(cal_preds, axis=0)
        self.test_pred = np.mean(test_preds, axis=0)
        self.cal_std = np.std(cal_preds, axis=0, ddof=0)
        self.test_std = np.std(test_preds, axis=0, ddof=0)
        self.summary = {
            "subset": self.subset,
            "base_model": self.base_model,
            "n_members": self.n_members,
            "seeds": self.seeds[: self.n_members],
            "created_at": utc_now(),
            "test_metrics": regression_metrics(prepared["y_test"], self.test_pred),
            "mean_test_dispersion": float(self.test_std.mean()),
            "note": "Ensemble dispersion is a heuristic, not a calibrated coverage guarantee.",
        }
        return self.summary

    def save(self, path: str | Path | None = None) -> Path:
        """Persist ensemble summary (member weights are stored in checkpoints)."""
        target = resolve_path(
            path or f"artifacts/experiments/{self.subset}_ensemble_{self.base_model}.json"
        )
        return write_json(self.summary, target)
