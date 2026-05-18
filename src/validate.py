"""Validation plots for uncertainty calibration and forecast intervals."""

from __future__ import annotations

from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np

from src.scoring import coverage


def _set_predictor_alpha(predictor, alpha: float) -> None:
    """Apply alpha using the predictor's safest available recalibration path."""
    if hasattr(predictor, "set_alpha"):
        predictor.set_alpha(float(alpha))
    elif getattr(predictor, "_train_data", None) is not None:
        predictor.alpha = float(alpha)
        predictor.fit(*predictor._train_data)
    else:
        predictor.alpha = float(alpha)


def coverage_plot(
    y_true,
    predictor,
    X_test,
    alphas: Optional[Iterable[float]] = None,
    title: str = "Coverage calibration",
):
    """
    Reliability diagram: empirical vs nominal coverage.

    Perfect calibration is the diagonal. Above it is conservative, below it is
    anti-conservative.
    """
    if alphas is None:
        alphas = np.linspace(0.02, 0.50, 25)

    old_alpha = getattr(predictor, "alpha", None)
    empirical = []
    for alpha in alphas:
        _set_predictor_alpha(predictor, float(alpha))
        _, lo, hi = predictor.predict(X_test)
        empirical.append(coverage(y_true, lo, hi))
    if old_alpha is not None:
        _set_predictor_alpha(predictor, float(old_alpha))

    nominal = 1.0 - np.asarray(list(alphas), dtype=float)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0.0, 1.0], [0.0, 1.0], "k--", lw=0.8, label="Perfect calibration")
    ax.scatter(nominal, empirical, s=30, color="#1D9E75", label="Model")
    ax.set_xlim(0.45, 1.01)
    ax.set_ylim(0.45, 1.01)
    ax.set_xlabel("Nominal coverage (1-alpha)")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(title)
    ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def reliability_diagram(*args, **kwargs):
    """Alias for ``coverage_plot`` used by the app and README."""
    return coverage_plot(*args, **kwargs)


def fan_chart(
    dates,
    y_true,
    y_hat,
    lo_50,
    hi_50,
    lo_80,
    hi_80,
    lo_95,
    hi_95,
    title: str = "Forecast with Uncertainty Bands",
):
    """
    Fan chart with three uncertainty bands: 50%, 80%, and 95%.

    This is the visual signature of the project.
    """
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.fill_between(dates, lo_95, hi_95, alpha=0.15, color="#1D9E75", label="95% PI")
    ax.fill_between(dates, lo_80, hi_80, alpha=0.25, color="#1D9E75", label="80% PI")
    ax.fill_between(dates, lo_50, hi_50, alpha=0.40, color="#1D9E75", label="50% PI")
    ax.plot(dates, y_hat, color="#0F6E56", linewidth=1.5, label="Forecast")
    ax.plot(dates, y_true, color="#1a1a1a", linewidth=1.0, alpha=0.7, label="Actual")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    return fig
