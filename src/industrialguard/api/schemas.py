"""Request and response schemas for the inference API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    subset: str = Field(default="FD001", description="C-MAPSS subset identifier")
    windows: list[list[list[float]]] = Field(
        ..., description="Array shaped [n_samples, sequence_length, n_features]"
    )
    coverages: list[float] = Field(
        default_factory=lambda: [0.90, 0.95], description="Requested conformal coverages"
    )
    clip_nonnegative: bool = Field(default=True, description="Clip RUL predictions at zero")


class WindowRequest(BaseModel):
    subset: str = "FD001"
    window: list[list[float]] = Field(..., description="One [sequence_length, n_features] window")
    coverages: list[float] = Field(default_factory=lambda: [0.90, 0.95])


class IntervalResponse(BaseModel):
    coverage: float
    lower: list[float]
    upper: list[float]
    calibration_quantile: float
    n_calibration: int


class PredictionResponse(BaseModel):
    subset: str
    model: str
    model_version: str
    n_samples: int
    sequence_length: int
    n_features: int
    predictions: list[float]
    intervals: dict[str, IntervalResponse] = Field(default_factory=dict)


class DriftEvaluateRequest(BaseModel):
    subset: str = "FD001"
    windows: list[list[list[float]]] = Field(
        ..., description="Windows used to compute per-window mean/std monitoring features"
    )


class MessageResponse(BaseModel):
    message: str
    detail: dict[str, Any] = Field(default_factory=dict)
