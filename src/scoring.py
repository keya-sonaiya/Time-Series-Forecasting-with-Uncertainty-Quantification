"""Proper scoring rules and interval diagnostics for uncertainty forecasts."""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
from scipy import stats


EPSILON = 1e-12


def _as_1d(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """Convert input to a finite one-dimensional float array."""
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _validate_same_length(*arrays: np.ndarray) -> None:
    """Validate that all arrays have identical length."""
    lengths = {len(array) for array in arrays}
    if len(lengths) != 1:
        raise ValueError(f"Arrays must have the same length. Got lengths: {sorted(lengths)}")


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """
    CRPS for a Gaussian predictive distribution.

    Proper scoring rule: lower is better and the units match ``y_true``.
    """
    y_arr = _as_1d(y_true, "y_true")
    mu_arr = _as_1d(mu, "mu")
    sigma_arr = np.maximum(_as_1d(sigma, "sigma"), EPSILON)
    _validate_same_length(y_arr, mu_arr, sigma_arr)

    z = (y_arr - mu_arr) / sigma_arr
    phi = stats.norm.pdf(z)
    Phi = stats.norm.cdf(z)
    return sigma_arr * (z * (2.0 * Phi - 1.0) + 2.0 * phi - 1.0 / np.sqrt(np.pi))


def crps_empirical(y_true: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """CRPS from ensemble samples. Works with any distributional shape."""
    y_arr = _as_1d(y_true, "y_true")
    sample_arr = np.asarray(samples, dtype=float)
    if sample_arr.ndim != 2:
        raise ValueError("samples must be a 2D array shaped (n_obs, n_samples).")
    if sample_arr.shape[0] != len(y_arr) and sample_arr.shape[1] == len(y_arr):
        sample_arr = sample_arr.T
    if sample_arr.shape[0] != len(y_arr):
        raise ValueError("samples must have one row per observation.")

    term1 = np.mean(np.abs(sample_arr - y_arr[:, None]), axis=1)
    pairs = np.abs(sample_arr[:, :, None] - sample_arr[:, None, :])
    term2 = np.mean(pairs, axis=(1, 2)) / 2.0
    return term1 - term2


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1,
) -> np.ndarray:
    """
    Winkler score: interval width plus miss penalties.

    Lower is better. ``alpha`` is the miscoverage level, e.g. 0.1 for a 90% PI.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    y_arr = _as_1d(y_true, "y_true")
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(y_arr, lo_arr, hi_arr)
    lo_arr, hi_arr = np.minimum(lo_arr, hi_arr), np.maximum(lo_arr, hi_arr)

    width = hi_arr - lo_arr
    penalty_lo = (2.0 / alpha) * np.maximum(lo_arr - y_arr, 0.0)
    penalty_hi = (2.0 / alpha) * np.maximum(y_arr - hi_arr, 0.0)
    return width + penalty_lo + penalty_hi


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Empirical prediction interval coverage."""
    y_arr = _as_1d(y_true, "y_true")
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(y_arr, lo_arr, hi_arr)
    lo_arr, hi_arr = np.minimum(lo_arr, hi_arr), np.maximum(lo_arr, hi_arr)
    return float(np.mean((y_arr >= lo_arr) & (y_arr <= hi_arr)))


def sharpness(lower: np.ndarray, upper: np.ndarray) -> float:
    """Mean interval width. Lower is sharper when coverage is comparable."""
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(lo_arr, hi_arr)
    lo_arr, hi_arr = np.minimum(lo_arr, hi_arr), np.maximum(lo_arr, hi_arr)
    return float(np.mean(hi_arr - lo_arr))


def mape(y_true: np.ndarray, y_hat: np.ndarray) -> float:
    """Mean absolute percentage error with zero-safe denominators."""
    y_arr = _as_1d(y_true, "y_true")
    yhat_arr = _as_1d(y_hat, "y_hat")
    _validate_same_length(y_arr, yhat_arr)
    denom = np.maximum(np.abs(y_arr), EPSILON)
    return float(np.mean(np.abs((y_arr - yhat_arr) / denom)) * 100.0)


def crps_skill_score(crps_model: float, crps_baseline: float) -> float:
    """
    Skill score = 1 - (CRPS_model / CRPS_baseline).

    Positive values are better than the baseline. Negative values are worse.
    """
    if crps_baseline <= 0:
        raise ValueError("crps_baseline must be positive.")
    return 1.0 - (crps_model / crps_baseline)


def sigma_from_interval(lower: np.ndarray, upper: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Approximate Gaussian sigma from a central prediction interval."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(lo_arr, hi_arr)
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    return np.maximum((np.maximum(lo_arr, hi_arr) - np.minimum(lo_arr, hi_arr)) / (2.0 * z), EPSILON)


def evaluate_all(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    sigma: Optional[np.ndarray] = None,
    alpha: float = 0.1,
    crps_baseline: Optional[float] = None,
) -> dict[str, float]:
    """Return point, interval, and proper scoring metrics in one dictionary."""
    y_arr = _as_1d(y_true, "y_true")
    yhat_arr = _as_1d(y_hat, "y_hat")
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(y_arr, yhat_arr, lo_arr, hi_arr)

    sigma_arr = sigma_from_interval(lo_arr, hi_arr, alpha=alpha) if sigma is None else _as_1d(sigma, "sigma")
    _validate_same_length(y_arr, sigma_arr)

    crps_value = float(np.mean(crps_gaussian(y_arr, yhat_arr, sigma_arr)))
    results = {
        "mae": round(float(np.mean(np.abs(y_arr - yhat_arr))), 4),
        "rmse": round(float(np.sqrt(np.mean((y_arr - yhat_arr) ** 2))), 4),
        "mape": round(mape(y_arr, yhat_arr), 4),
        "crps": round(crps_value, 4),
        "coverage": round(coverage(y_arr, lo_arr, hi_arr), 4),
        "sharpness": round(sharpness(lo_arr, hi_arr), 4),
        "winkler": round(float(np.mean(winkler_score(y_arr, lo_arr, hi_arr, alpha))), 4),
    }
    if crps_baseline is not None:
        results["crps_skill_score"] = round(crps_skill_score(crps_value, crps_baseline), 4)
    return results


def stable_volatile_masks(
    y_true: np.ndarray,
    window: int = 7,
    volatile_quantile: float = 0.75,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify periods into stable and volatile regimes using rolling volatility."""
    y_arr = _as_1d(y_true, "y_true")
    if window <= 1:
        raise ValueError("window must be greater than 1.")
    if not 0.0 < volatile_quantile < 1.0:
        raise ValueError("volatile_quantile must be in (0, 1).")

    pct_change = np.abs(np.diff(y_arr, prepend=y_arr[0]))
    rolling = np.array(
        [
            np.std(pct_change[max(0, idx - window + 1) : idx + 1])
            for idx in range(len(pct_change))
        ]
    )
    threshold = float(np.quantile(rolling, volatile_quantile))
    volatile = rolling >= threshold
    stable = ~volatile
    return stable, volatile


def coverage_by_regime(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    window: int = 7,
    volatile_quantile: float = 0.75,
) -> dict[str, float]:
    """Report coverage and sharpness separately for stable and volatile periods."""
    y_arr = _as_1d(y_true, "y_true")
    lo_arr = _as_1d(lower, "lower")
    hi_arr = _as_1d(upper, "upper")
    _validate_same_length(y_arr, lo_arr, hi_arr)
    stable, volatile = stable_volatile_masks(y_arr, window=window, volatile_quantile=volatile_quantile)

    def safe_metric(mask: np.ndarray, fn) -> float:
        if not np.any(mask):
            return float("nan")
        return round(float(fn(y_arr[mask], lo_arr[mask], hi_arr[mask])), 4)

    return {
        "stable_coverage": safe_metric(stable, coverage),
        "volatile_coverage": safe_metric(volatile, coverage),
        "stable_sharpness": safe_metric(stable, lambda _y, lo, hi: sharpness(lo, hi)),
        "volatile_sharpness": safe_metric(volatile, lambda _y, lo, hi: sharpness(lo, hi)),
    }


def evaluate_horizons(
    y_true: np.ndarray,
    y_hat: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    horizons: Iterable[int] = (1, 7, 30),
    alpha: float = 0.1,
) -> dict[int, Mapping[str, float]]:
    """Evaluate metrics at horizons h=1, h=7, and h=30.

    If arrays are 2D, columns are interpreted as explicit forecast horizons.
    If arrays are 1D, the metric is cumulative through the first ``h`` test
    observations, which is useful for one-step-ahead backtests.
    """
    arrays = [np.asarray(values, dtype=float) for values in (y_true, y_hat, lower, upper)]
    is_matrix = arrays[0].ndim == 2
    results: dict[int, Mapping[str, float]] = {}
    for horizon in horizons:
        if horizon <= 0:
            raise ValueError("horizons must be positive.")
        if is_matrix:
            idx = horizon - 1
            if any(array.shape[1] <= idx for array in arrays):
                continue
            slices = [array[:, idx] for array in arrays]
        else:
            end = min(horizon, len(arrays[0]))
            slices = [array[:end] for array in arrays]
        results[int(horizon)] = evaluate_all(*slices, alpha=alpha)
    return results
