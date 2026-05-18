"""Leakage-safe feature engineering utilities for daily time series."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_LAGS: Tuple[int, ...] = (1, 7, 14, 30)
DEFAULT_WINDOWS: Tuple[int, ...] = (7, 14, 30)
CALENDAR_FEATURES: Tuple[str, ...] = (
    "day_of_week",
    "month",
    "week_of_year",
    "is_weekend",
    "quarter",
)


def _as_positive_ints(values: Iterable[int], name: str) -> List[int]:
    """Validate and normalize lag/window values."""
    normalized = [int(value) for value in values]
    if not normalized:
        raise ValueError(f"{name} must contain at least one value.")
    if any(value <= 0 for value in normalized):
        raise ValueError(f"{name} must contain only positive integers.")
    return normalized


def _ensure_datetime(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Return a copy with ``date_col`` converted to pandas datetime."""
    if date_col not in df.columns:
        raise KeyError(f"Missing required date column: {date_col!r}")
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col], errors="raise")
    return out


def add_calendar_features(df: pd.DataFrame, date_col: str = "ds") -> pd.DataFrame:
    """Add day_of_week, month, week_of_year, is_weekend, and quarter features."""
    out = _ensure_datetime(df, date_col)
    out["day_of_week"] = out[date_col].dt.dayofweek.astype(int)
    out["month"] = out[date_col].dt.month.astype(int)
    out["week_of_year"] = out[date_col].dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["quarter"] = out[date_col].dt.quarter.astype(int)
    return out


def add_lag_features(
    df: pd.DataFrame,
    target_col: str,
    lags: Sequence[int] = DEFAULT_LAGS,
    sort_col: str = "ds",
) -> pd.DataFrame:
    """Add leakage-safe lag features sorted by time.

    Each lag feature is computed with ``shift(lag)`` so the row at time ``t`` can
    only use target observations from strictly earlier timestamps.
    """
    if target_col not in df.columns:
        raise KeyError(f"Missing required target column: {target_col!r}")
    if sort_col not in df.columns:
        raise KeyError(f"Missing required sort column: {sort_col!r}")

    normalized_lags = _as_positive_ints(lags, "lags")
    out = df.sort_values(sort_col, kind="mergesort").copy()
    for lag in normalized_lags:
        out[f"lag_{lag}"] = out[target_col].shift(lag)
    return out


def add_rolling_features(
    df: pd.DataFrame,
    target_col: str,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Add rolling mean, std, and max features using only prior observations.

    The target is shifted by one before every rolling aggregation. This prevents
    the current target value from leaking into its own predictors.
    """
    if target_col not in df.columns:
        raise KeyError(f"Missing required target column: {target_col!r}")

    normalized_windows = _as_positive_ints(windows, "windows")
    out = df.copy()
    shifted = out[target_col].shift(1)
    for window in normalized_windows:
        out[f"rolling_mean_{window}"] = shifted.rolling(window=window).mean()
        out[f"rolling_std_{window}"] = shifted.rolling(window=window).std()
        out[f"rolling_max_{window}"] = shifted.rolling(window=window).max()
    return out


def build_features(
    df: pd.DataFrame,
    target_col: str = "y",
    external_cols: Optional[Sequence[str]] = None,
    date_col: str = "ds",
    lags: Sequence[int] = DEFAULT_LAGS,
    windows: Sequence[int] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Run the full leakage-safe feature pipeline.

    Parameters
    ----------
    df:
        Input data with at least a date column and target column.
    target_col:
        Name of the target column.
    external_cols:
        Optional exogenous feature columns. These must already be known at the
        prediction timestamp; the function does not lag them automatically.
    date_col:
        Date column name. The returned frame always uses ``ds`` for the date.
    lags:
        Positive target lags to create.
    windows:
        Positive rolling windows to create after a one-step shift.

    Returns
    -------
    pd.DataFrame
        Feature rows with no missing feature values, followed by target and ds.
    """
    external = list(external_cols or [])
    missing = [col for col in [target_col, date_col, *external] if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}")

    out = _ensure_datetime(df, date_col)
    if date_col != "ds":
        out = out.rename(columns={date_col: "ds"})
        date_col = "ds"

    normalized_lags = _as_positive_ints(lags, "lags")
    normalized_windows = _as_positive_ints(windows, "windows")

    out = add_calendar_features(out, date_col=date_col)
    out = add_lag_features(out, target_col=target_col, lags=normalized_lags, sort_col=date_col)
    out = add_rolling_features(out, target_col=target_col, windows=normalized_windows)

    feature_cols = (
        list(CALENDAR_FEATURES)
        + [f"lag_{lag}" for lag in normalized_lags]
        + [
            f"rolling_{stat}_{window}"
            for stat in ("mean", "std", "max")
            for window in normalized_windows
        ]
        + external
    )
    return out.dropna(subset=feature_cols)[feature_cols + [target_col, "ds"]].reset_index(
        drop=True
    )


def time_ordered_train_cal_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_size: float = 0.70,
    cal_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split arrays in chronological order into train, calibration, and test sets."""
    if not 0 < train_size < 1:
        raise ValueError("train_size must be in (0, 1).")
    if not 0 < cal_size < 1:
        raise ValueError("cal_size must be in (0, 1).")
    if train_size + cal_size >= 1:
        raise ValueError("train_size + cal_size must leave room for a test set.")
    if len(X) != len(y):
        raise ValueError("X and y must have the same length.")

    n = len(X)
    n_train = int(n * train_size)
    n_cal = int(n * cal_size)
    if min(n_train, n_cal, n - n_train - n_cal) <= 0:
        raise ValueError("Not enough observations for a 70/15/15 chronological split.")

    cal_end = n_train + n_cal
    return X[:n_train], y[:n_train], X[n_train:cal_end], y[n_train:cal_end], X[cal_end:], y[cal_end:]
