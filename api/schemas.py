"""Pydantic schemas for the forecast API."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, model_validator


class ForecastRequest(BaseModel):
    """Historical observations used to produce feature rows and forecasts."""

    dates: List[str] = Field(..., min_length=31)
    values: List[float] = Field(..., min_length=31)
    alpha: float = Field(default=0.1, gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_lengths(self) -> "ForecastRequest":
        """Dates and values must align one-to-one."""
        if len(self.dates) != len(self.values):
            raise ValueError("dates and values must have the same length.")
        return self


class ForecastResponse(BaseModel):
    """Point forecasts and conformal prediction intervals."""

    forecast: List[float]
    lower: List[float]
    upper: List[float]
    coverage_level: float
