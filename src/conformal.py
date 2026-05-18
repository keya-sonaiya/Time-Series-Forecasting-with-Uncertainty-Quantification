"""Conformal prediction intervals for time-series forecasting."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from lightgbm import LGBMRegressor


def _finite_sample_level(alpha: float, n: int) -> float:
    """Finite-sample conformal quantile level with the required ``+1`` term."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    if n <= 0:
        raise ValueError("Need at least one calibration residual.")
    level = np.ceil((1.0 - alpha) * (n + 1)) / n
    return float(np.clip(level, 0.0, 1.0))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Return the finite-sample conformal quantile using the higher order statistic."""
    clean_scores = np.asarray(scores, dtype=float)
    if clean_scores.ndim != 1:
        clean_scores = clean_scores.ravel()
    if len(clean_scores) == 0:
        raise ValueError("Calibration scores cannot be empty.")
    level = _finite_sample_level(alpha, len(clean_scores))
    try:
        return float(np.quantile(clean_scores, level, method="higher"))
    except TypeError:  # pragma: no cover - for older NumPy versions
        return float(np.quantile(clean_scores, level, interpolation="higher"))


class SplitConformalPredictor:
    """
    Split conformal prediction.

    Finite-sample coverage guarantee: P(y in [yhat +/- qhat]) >= 1-alpha.
    Assumption: calibration and test residuals are exchangeable. The
    calibration set is never used to fit the base model.
    """

    def __init__(self, base_model=None, alpha: float = 0.1):
        self.model = base_model or LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            random_state=42,
            verbosity=-1,
        )
        self.alpha = alpha
        self.qhat: Optional[float] = None
        self.residuals_: Optional[np.ndarray] = None
        self._train_data: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> "SplitConformalPredictor":
        """Fit the base model on train, then calibrate residuals on calibration."""
        self._train_data = (X_train, y_train, X_cal, y_cal)
        self.model.fit(X_train, y_train)
        self.residuals_ = np.abs(np.asarray(y_cal, dtype=float) - self.model.predict(X_cal))
        self.qhat = _conformal_quantile(self.residuals_, self.alpha)
        return self

    def set_alpha(self, alpha: float) -> "SplitConformalPredictor":
        """Recalibrate the interval width for a new alpha without retraining."""
        self.alpha = alpha
        if self.residuals_ is None:
            if self._train_data is None:
                raise RuntimeError("Call fit before set_alpha.")
            return self.fit(*self._train_data)
        self.qhat = _conformal_quantile(self.residuals_, self.alpha)
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return point forecast, lower bound, and upper bound."""
        if self.qhat is None:
            raise RuntimeError("Call fit before predict.")
        yhat = np.asarray(self.model.predict(X), dtype=float)
        return yhat, yhat - self.qhat, yhat + self.qhat

    @property
    def is_adaptive(self) -> bool:
        """Fixed-width split conformal intervals are not adaptive."""
        return False


class CQRPredictor:
    """
    Conformalized Quantile Regression.

    Adaptive intervals are wider during volatile periods and narrower during
    stable periods. The conformity score is exactly max(q_lo - y, y - q_hi).
    """

    def __init__(self, alpha: float = 0.1, **lgbm_kwargs):
        self.alpha = alpha
        self.lgbm_kwargs = {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "verbosity": -1,
        }
        self.lgbm_kwargs.update(lgbm_kwargs)
        self.lo_model: LGBMRegressor
        self.hi_model: LGBMRegressor
        self._build_models()
        self.qhat: Optional[float] = None
        self.scores_: Optional[np.ndarray] = None
        self._train_data: Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    def _build_models(self) -> None:
        """Build quantile LightGBM models for the current alpha."""
        self.lo_model = LGBMRegressor(
            objective="quantile",
            alpha=self.alpha / 2.0,
            **self.lgbm_kwargs,
        )
        self.hi_model = LGBMRegressor(
            objective="quantile",
            alpha=1.0 - self.alpha / 2.0,
            **self.lgbm_kwargs,
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> "CQRPredictor":
        """Fit quantile models on train only and conformalize on calibration."""
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be in (0, 1).")
        self._train_data = (X_train, y_train, X_cal, y_cal)
        self._build_models()
        self.lo_model.fit(X_train, y_train)
        self.hi_model.fit(X_train, y_train)

        lo_cal = np.asarray(self.lo_model.predict(X_cal), dtype=float)
        hi_cal = np.asarray(self.hi_model.predict(X_cal), dtype=float)
        lo_cal, hi_cal = np.minimum(lo_cal, hi_cal), np.maximum(lo_cal, hi_cal)

        y_cal_arr = np.asarray(y_cal, dtype=float)
        self.scores_ = np.maximum(lo_cal - y_cal_arr, y_cal_arr - hi_cal)
        self.qhat = _conformal_quantile(self.scores_, self.alpha)
        return self

    def set_alpha(self, alpha: float) -> "CQRPredictor":
        """Set a new alpha and recompute qhat from stored calibration scores.

        The trained quantile functions remain fixed. For any fixed lower/upper
        functions, conformalizing their calibration scores at a new alpha still
        gives the split-conformal coverage guarantee, while avoiding expensive
        model refits in reliability diagrams and fan charts.
        """
        self.alpha = alpha
        if self.scores_ is None:
            if self._train_data is None:
                raise RuntimeError("Call fit before set_alpha.")
            return self.fit(*self._train_data)
        self.qhat = _conformal_quantile(self.scores_, self.alpha)
        return self

    def refit_for_alpha(self, alpha: float) -> "CQRPredictor":
        """Rebuild quantile models for alpha, then conformalize on calibration."""
        self.alpha = alpha
        if self._train_data is None:
            raise RuntimeError("Call fit before set_alpha.")
        return self.fit(*self._train_data)

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return midpoint forecast, lower bound, and upper bound."""
        if self.qhat is None:
            raise RuntimeError("Call fit before predict.")
        lo_raw = np.asarray(self.lo_model.predict(X), dtype=float)
        hi_raw = np.asarray(self.hi_model.predict(X), dtype=float)
        base_lo, base_hi = np.minimum(lo_raw, hi_raw), np.maximum(lo_raw, hi_raw)
        lo = base_lo - self.qhat
        hi = base_hi + self.qhat
        lower, upper = np.minimum(lo, hi), np.maximum(lo, hi)
        mid = (lower + upper) / 2.0
        return mid, lower, upper

    @property
    def is_adaptive(self) -> bool:
        """CQR interval width varies by prediction point."""
        return True
