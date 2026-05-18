import numpy as np
import pytest

from src.scoring import (
    coverage,
    coverage_by_regime,
    crps_gaussian,
    crps_skill_score,
    evaluate_all,
    evaluate_horizons,
    sharpness,
    winkler_score,
)


def test_crps_perfect_forecast():
    y = np.array([1.0, 2.0, 3.0])
    sigma = np.full(3, 1e-6)
    crps = crps_gaussian(y, y, sigma)
    assert np.all(crps < 0.01), "CRPS for perfect forecast should be near 0"


def test_winkler_penalizes_misses():
    y = np.array([5.0])
    lo = np.array([1.0])
    hi = np.array([3.0])
    score = winkler_score(y, lo, hi, alpha=0.1)
    width = hi - lo
    assert score[0] > width[0]
    assert score[0] == pytest.approx(42.0)


def test_coverage_and_sharpness():
    y = np.array([1.0, 2.0, 5.0, 10.0])
    lo = np.array([0.0, 1.5, 4.0, 0.0])
    hi = np.array([2.0, 2.5, 6.0, 8.0])
    assert coverage(y, lo, hi) == 0.75
    assert sharpness(lo, hi) == pytest.approx(3.25)


def test_crps_skill_score_positive_when_model_better():
    assert crps_skill_score(2.0, 4.0) == 0.5


def test_evaluate_all_reports_required_metrics():
    y = np.array([10.0, 12.0, 15.0])
    yhat = np.array([9.0, 12.5, 14.0])
    lo = yhat - 2.0
    hi = yhat + 2.0
    metrics = evaluate_all(y, yhat, lo, hi, alpha=0.1, crps_baseline=3.0)
    assert {"mae", "rmse", "mape", "crps", "winkler", "coverage", "sharpness", "crps_skill_score"}.issubset(
        metrics
    )


def test_regime_and_horizon_reports():
    y = np.array([10, 10, 11, 10, 12, 20, 35, 33, 32, 31], dtype=float)
    yhat = y.copy()
    lo = y - 2.0
    hi = y + 2.0
    regimes = coverage_by_regime(y, lo, hi, window=3)
    horizons = evaluate_horizons(y, yhat, lo, hi, horizons=(1, 7, 30))
    assert "stable_coverage" in regimes
    assert set(horizons) == {1, 7, 30}
