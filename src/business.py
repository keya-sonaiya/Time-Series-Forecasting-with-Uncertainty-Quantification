"""Business decision utilities built from calibrated prediction intervals."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def inventory_policy(
    lower: np.ndarray,
    upper: np.ndarray,
    holding_cost: float = 0.1,
    stockout_cost: float = 1.0,
) -> dict[str, np.ndarray]:
    """
    Inventory planning from prediction intervals.

    Safety stock is the lower bound and max order is the upper bound. The
    stockout cost is included in the returned policy metadata for downstream
    optimization even though interval width drives this simple policy's cost.
    """
    if holding_cost < 0 or stockout_cost < 0:
        raise ValueError("holding_cost and stockout_cost must be non-negative.")
    lower_arr = np.asarray(lower, dtype=float)
    upper_arr = np.asarray(upper, dtype=float)
    lower_arr, upper_arr = np.minimum(lower_arr, upper_arr), np.maximum(lower_arr, upper_arr)
    expected_overstock_cost = (upper_arr - lower_arr) * holding_cost
    return {
        "safety_stock": lower_arr,
        "max_order": upper_arr,
        "expected_cost_per_unit": expected_overstock_cost,
        "stockout_cost": np.full_like(expected_overstock_cost, stockout_cost, dtype=float),
    }


def anomaly_flags(y_true: np.ndarray, lower_99: np.ndarray, upper_99: np.ndarray) -> np.ndarray:
    """
    Flag actuals outside the 99% PI as genuine anomalies.

    These are treated as distribution-shift events rather than routine forecast
    errors.
    """
    y_arr = np.asarray(y_true, dtype=float)
    lo_arr = np.asarray(lower_99, dtype=float)
    hi_arr = np.asarray(upper_99, dtype=float)
    lo_arr, hi_arr = np.minimum(lo_arr, hi_arr), np.maximum(lo_arr, hi_arr)
    return (y_arr < lo_arr) | (y_arr > hi_arr)


def _apply_alpha(predictor, alpha: float) -> None:
    """Update predictor alpha while preserving conformal calibration semantics."""
    if hasattr(predictor, "set_alpha"):
        predictor.set_alpha(float(alpha))
    elif getattr(predictor, "_train_data", None) is not None:
        predictor.alpha = float(alpha)
        predictor.fit(*predictor._train_data)
    else:
        predictor.alpha = float(alpha)


def cost_coverage_curve(
    y_true,
    predictor,
    X_test,
    alphas: Optional[Iterable[float]] = None,
    holding_cost: float = 0.1,
    stockout_cost: float = 5.0,
) -> pd.DataFrame:
    """
    Compute coverage and expected inventory cost for a range of alpha values.

    Expected cost combines two competing terms so the curve is a genuine
    trade-off rather than a monotonic function of interval width alone:

    - Holding cost: wider intervals (lower alpha) mean more safety stock
      carried, which costs ``holding_cost`` per unit of interval width.
    - Stockout cost: undercovered intervals (higher alpha) mean the actual
      value falls outside the interval more often, which costs
      ``stockout_cost`` per unit of miscoverage probability.

    The optimal alpha is the row with the lowest total expected cost.
    """
    if holding_cost < 0:
        raise ValueError("holding_cost must be non-negative.")
    if stockout_cost < 0:
        raise ValueError("stockout_cost must be non-negative.")
    if alphas is None:
        alphas = np.linspace(0.05, 0.50, 20)

    from src.scoring import coverage, sharpness

    old_alpha = getattr(predictor, "alpha", None)
    rows = []
    for alpha in alphas:
        _apply_alpha(predictor, float(alpha))
        _, lo, hi = predictor.predict(X_test)
        empirical_coverage = coverage(y_true, lo, hi)
        avg_width = sharpness(lo, hi)
        expected_holding_cost = avg_width * holding_cost
        expected_stockout_cost = (1.0 - empirical_coverage) * stockout_cost
        rows.append(
            {
                "alpha": float(alpha),
                "nominal_coverage": 1.0 - float(alpha),
                "empirical_coverage": empirical_coverage,
                "avg_interval_width": avg_width,
                "expected_holding_cost": expected_holding_cost,
                "expected_stockout_cost": expected_stockout_cost,
                "expected_cost": expected_holding_cost + expected_stockout_cost,
            }
        )
    if old_alpha is not None:
        _apply_alpha(predictor, float(old_alpha))

    curve = pd.DataFrame(rows)
    if not curve.empty:
        curve["is_cost_optimal"] = curve["expected_cost"].eq(curve["expected_cost"].min())
    return curve