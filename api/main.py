"""FastAPI service for serving a serialized conformal forecaster."""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from api.schemas import ForecastRequest, ForecastResponse
from src.features import build_features


app = FastAPI(title="TS-UQ Forecaster API", version="1.0.0")

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/cqr_model.pkl"))


@app.get("/health")
def health() -> dict[str, object]:
    """Health check with model-path visibility."""
    return {"status": "ok", "model_path": str(MODEL_PATH), "model_exists": MODEL_PATH.exists()}


def _load_predictor():
    """Load a serialized conformal predictor."""
    if not MODEL_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Model file not found at {MODEL_PATH}. Train and serialize a predictor first.",
        )
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


@app.post("/forecast", response_model=ForecastResponse)
def forecast(request: ForecastRequest) -> ForecastResponse:
    """
    POST /forecast

    Input: list of historical ``(date, value)`` observations.
    Output: point forecast plus lower/upper prediction intervals for feature-valid rows.
    """
    predictor = _load_predictor()
    try:
        if hasattr(predictor, "set_alpha"):
            predictor.set_alpha(request.alpha)
        else:
            predictor.alpha = request.alpha

        df = pd.DataFrame({"ds": request.dates, "y": request.values})
        df["ds"] = pd.to_datetime(df["ds"], errors="raise")
        feat_df = build_features(df)
        feature_cols = [col for col in feat_df.columns if col not in {"ds", "y"}]
        X = feat_df[feature_cols].to_numpy(dtype=float)
        y_hat, lo, hi = predictor.predict(X)
        return ForecastResponse(
            forecast=y_hat.tolist(),
            lower=lo.tolist(),
            upper=hi.tolist(),
            coverage_level=1.0 - float(predictor.alpha),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
