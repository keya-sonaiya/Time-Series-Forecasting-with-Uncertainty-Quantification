"""Forecasting model wrappers with time-series-safe validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.linear_model import BayesianRidge


def expanding_window_splits(
    n_samples: int,
    n_splits: int = 5,
    validation_size: Optional[int] = None,
    min_train_size: Optional[int] = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield chronological expanding-window train/validation indices.

    This is the only cross-validation strategy used by the project. It never
    shuffles observations and every validation window occurs after its training
    window.
    """
    if n_splits < 5:
        raise ValueError("Use at least 5 expanding-window folds.")
    if n_samples <= n_splits + 1:
        raise ValueError("Not enough observations for expanding-window validation.")

    validation_size = validation_size or max(1, n_samples // (n_splits + 2))
    min_train_size = min_train_size or n_samples - validation_size * n_splits
    if min_train_size <= 0:
        raise ValueError("validation_size is too large for the requested folds.")

    for fold in range(n_splits):
        train_end = min_train_size + fold * validation_size
        val_end = train_end + validation_size
        if val_end > n_samples:
            break
        yield np.arange(train_end), np.arange(train_end, val_end)


class NaiveSeasonalBaseline:
    """Seasonal naive baseline. Every production model should beat this floor."""

    def __init__(self, season_length: int = 7):
        if season_length <= 0:
            raise ValueError("season_length must be positive.")
        self.season_length = int(season_length)
        self.last_season: Optional[np.ndarray] = None

    def fit(self, y: np.ndarray) -> "NaiveSeasonalBaseline":
        """Store the last observed seasonal cycle."""
        values = np.asarray(y, dtype=float)
        if len(values) < self.season_length:
            raise ValueError("Need at least season_length observations.")
        self.last_season = values[-self.season_length :]
        return self

    def predict(self, n_ahead: int) -> np.ndarray:
        """Repeat the last seasonal cycle for ``n_ahead`` periods."""
        if self.last_season is None:
            raise RuntimeError("Call fit before predict.")
        if n_ahead <= 0:
            raise ValueError("n_ahead must be positive.")
        repeats = (n_ahead // self.season_length) + 1
        return np.tile(self.last_season, repeats)[:n_ahead]


class LightGBMForecaster:
    """Main point-prediction workhorse. Wrap with conformal predictors for UQ."""

    def __init__(self, **kwargs):
        params = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbosity": -1,
        }
        params.update(kwargs)
        self.model = LGBMRegressor(**params)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LightGBMForecaster":
        """Fit the model on the training split only."""
        self.model.fit(X_train, y_train, eval_set=[(X_train, y_train)], callbacks=[])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return point forecasts."""
        return np.asarray(self.model.predict(X), dtype=float)

    @property
    def feature_importances_(self) -> np.ndarray:
        """LightGBM split-count feature importances."""
        return self.model.feature_importances_


class ProphetForecaster:
    """Prophet wrapper with a small common forecasting interface."""

    def __init__(self, **kwargs):
        try:
            from prophet import Prophet
        except ImportError as exc:  # pragma: no cover - depends on optional binary wheels
            raise ImportError("Install prophet>=1.1.5 to use ProphetForecaster.") from exc

        params = {"interval_width": 0.9, "daily_seasonality": False}
        params.update(kwargs)
        self.model = Prophet(**params)

    def fit(self, df: pd.DataFrame) -> "ProphetForecaster":
        """Fit Prophet on a DataFrame with ``ds`` and ``y`` columns."""
        required = {"ds", "y"}
        if not required.issubset(df.columns):
            raise KeyError("ProphetForecaster.fit requires columns: ds, y")
        self.model.fit(df[["ds", "y"]])
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict for the supplied ``ds`` dates."""
        forecast = self.model.predict(df[["ds"]])
        return forecast["yhat"].to_numpy(dtype=float)


class BayesianRidgeForecaster:
    """Probabilistic linear baseline for CRPS comparison against conformal UQ."""

    def __init__(self):
        self.model = BayesianRidge()

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "BayesianRidgeForecaster":
        """Fit the Bayesian ridge model."""
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return posterior predictive means."""
        return np.asarray(self.model.predict(X), dtype=float)

    def predict_with_uncertainty(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior predictive mean and standard deviation for CRPS."""
        mu, std = self.model.predict(X, return_std=True)
        return np.asarray(mu, dtype=float), np.asarray(std, dtype=float)


@dataclass
class WeightedEnsemble:
    """Weighted ensemble of fitted models.

    Weights are learned on the calibration set only by minimizing calibration
    MAE under a non-negative simplex constraint.
    """

    models: Sequence[object]
    weights: Optional[Sequence[float]] = None

    def __post_init__(self) -> None:
        if not self.models:
            raise ValueError("WeightedEnsemble requires at least one model.")
        if self.weights is None:
            self.weights = [1.0 / len(self.models)] * len(self.models)
        if len(self.weights) != len(self.models):
            raise ValueError("weights must have the same length as models.")

    def fit_weights(self, X_cal: np.ndarray, y_cal: np.ndarray) -> "WeightedEnsemble":
        """Learn weights by minimizing MAE on the sacred calibration split."""
        predictions = np.vstack([model.predict(X_cal) for model in self.models])

        def objective(weights: np.ndarray) -> float:
            ensemble_pred = np.average(predictions, axis=0, weights=weights)
            return float(np.mean(np.abs(y_cal - ensemble_pred)))

        n_models = len(self.models)
        result = minimize(
            objective,
            x0=np.full(n_models, 1.0 / n_models),
            bounds=[(0.0, 1.0)] * n_models,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
            method="SLSQP",
            options={"maxiter": 500, "ftol": 1e-9},
        )
        if not result.success:
            errors = np.array([np.mean(np.abs(y_cal - pred)) for pred in predictions])
            inverse_errors = 1.0 / np.maximum(errors, 1e-12)
            self.weights = (inverse_errors / inverse_errors.sum()).tolist()
        else:
            self.weights = np.clip(result.x, 0.0, 1.0).tolist()
            total = float(np.sum(self.weights))
            self.weights = (np.asarray(self.weights) / total).tolist()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return weighted average predictions."""
        preds = np.array([model.predict(X) for model in self.models])
        return np.average(preds, axis=0, weights=np.asarray(self.weights, dtype=float))
