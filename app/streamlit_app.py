"""Interactive dashboard for calibrated time-series forecasts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from src.business import anomaly_flags, cost_coverage_curve
from src.conformal import CQRPredictor, SplitConformalPredictor
from src.features import build_features, time_ordered_train_cal_test_split
from src.models import LightGBMForecaster, NaiveSeasonalBaseline
from src.scoring import (
    coverage,
    coverage_by_regime,
    crps_gaussian,
    crps_skill_score,
    evaluate_all,
    evaluate_horizons,
)


# Smallest feature-row count that yields a non-degenerate 70/15/15 split.
MIN_FEATURE_ROWS = 40

st.set_page_config(page_title="TS Forecaster + UQ", layout="wide", page_icon="📈")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}

    .app-header {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.1rem;
    }
    .app-header h1 {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        background: linear-gradient(90deg, #0F6E56, #1D9E75 55%, #4FC79A);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .app-subtitle {
        color: rgba(120, 120, 120, 0.95);
        font-size: 0.98rem;
        margin-top: 0.15rem;
        margin-bottom: 1.1rem;
    }
    .pill-row {display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1.3rem;}
    .pill {
        display: inline-block;
        padding: 0.18rem 0.7rem;
        border-radius: 999px;
        background: rgba(29, 158, 117, 0.10);
        color: #0F6E56;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(29, 158, 117, 0.25);
    }
    div[data-testid="stMetric"] {
        background: rgba(127, 127, 127, 0.05);
        border: 1px solid rgba(127, 127, 127, 0.15);
        border-radius: 0.6rem;
        padding: 0.7rem 0.9rem 0.5rem 0.9rem;
    }
    div[data-testid="stMetricLabel"] {font-size: 0.82rem; opacity: 0.85;}
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 0.4rem;
        margin-bottom: 0.4rem;
    }
    .status-badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 0.4rem;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .status-good {background: rgba(29,158,117,0.14); color: #0F6E56;}
    .status-warn {background: rgba(219,158,17,0.16); color: #8a5b00;}
    .status-bad {background: rgba(220,53,69,0.14); color: #b02a37;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="app-header"><h1>📈 Time Series Forecasting + Uncertainty Quantification</h1></div>
    <div class="app-subtitle">Conformal prediction intervals with honest, finite-sample coverage guarantees.</div>
    <div class="pill-row">
        <span class="pill">Conformal Prediction</span>
        <span class="pill">CRPS</span>
        <span class="pill">Winkler Score</span>
        <span class="pill">Fan Charts</span>
        <span class="pill">Regime Diagnostics</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_uploaded_csv(uploaded_file) -> pd.DataFrame:
    """Read a user CSV and normalize the first two columns to ds/y."""
    data = pd.read_csv(uploaded_file)
    if data.shape[1] < 2:
        raise ValueError("CSV must contain at least a date column and target column.")
    renamed = data.copy()
    renamed = renamed.rename(columns={renamed.columns[0]: "ds", renamed.columns[1]: "y"})
    renamed["ds"] = pd.to_datetime(renamed["ds"], errors="raise")
    renamed["y"] = pd.to_numeric(renamed["y"], errors="raise")
    return renamed.sort_values("ds").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def _load_m4_daily_sample(max_points: int = 650) -> pd.DataFrame:
    """Load a bundled M4 daily series for the demo toggle.

    Prefers the full raw file if ``data/download_data.py`` has been run, and
    otherwise falls back to the small ``ds,y`` CSV that ships with the repo so
    the demo works out of the box with no download step.
    """
    raw_candidates = [
        PROJECT_ROOT / "data" / "raw" / "Daily-train.csv",
        PROJECT_ROOT / "data" / "Daily-train.csv",
        REPO_ROOT / "data" / "Daily-train.csv",
    ]
    raw_path = next((candidate for candidate in raw_candidates if candidate.exists()), None)
    if raw_path is not None:
        row = pd.read_csv(raw_path, nrows=1).iloc[0]
        values = pd.to_numeric(row.iloc[1:], errors="coerce").dropna().to_numpy(dtype=float)
        values = values[-max_points:] if len(values) > max_points else values
        dates = pd.date_range("2015-01-01", periods=len(values), freq="D")
        return pd.DataFrame({"ds": dates, "y": values})

    sample_path = PROJECT_ROOT / "data" / "sample_m4_daily_upload.csv"
    if sample_path.exists():
        sample = pd.read_csv(sample_path)
        sample["ds"] = pd.to_datetime(sample["ds"], errors="raise")
        sample["y"] = pd.to_numeric(sample["y"], errors="raise")
        return sample.sort_values("ds").reset_index(drop=True)

    raise FileNotFoundError(
        "No bundled sample data found. Run `python data/download_data.py` for the "
        "full M4 daily dataset, or upload your own CSV."
    )


def _make_predictor(method: str, alpha: float):
    """Create the requested conformal predictor."""
    if "CQR" in method:
        return CQRPredictor(alpha=alpha)
    base = LightGBMForecaster().model
    return SplitConformalPredictor(base_model=base, alpha=alpha)


def _predict_interval_at_alpha(predictor, alpha: float, X_test: np.ndarray):
    """Recalibrate or refit a predictor at alpha and return interval forecasts."""
    if hasattr(predictor, "set_alpha"):
        predictor.set_alpha(float(alpha))
    else:
        predictor.alpha = float(alpha)
        predictor.fit(*predictor._train_data)
    return predictor.predict(X_test)


with st.sidebar:
    st.header("⚙️ Controls")
    uploaded = st.file_uploader("Upload CSV (date col + target col)", type=["csv"])
    use_demo = st.toggle("Use bundled M4 sample", value=uploaded is None)
    alpha = st.slider(
        "Coverage level α",
        0.05,
        0.50,
        0.10,
        step=0.05,
        help="Lower α = wider intervals = higher coverage",
    )
    horizon = st.selectbox("Highlight horizon", [1, 7, 30], index=0)
    method = st.radio("UQ Method", ["CQR (Adaptive)", "Split Conformal (Fixed)"])
    regime_shock = st.toggle(
        "Inject regime shock",
        value=False,
        help="Simulates a COVID-like step change in test data",
    )

    with st.expander("💰 Business cost assumptions"):
        holding_cost = st.slider(
            "Holding cost (per unit of interval width)",
            0.0,
            1.0,
            0.1,
            step=0.05,
            help="Cost of carrying safety stock implied by wider intervals.",
        )
        stockout_cost = st.slider(
            "Stockout cost (per unit of miscoverage)",
            0.0,
            500.0,
            100.0,
            step=10.0,
            help="Cost incurred when the actual value falls outside the interval.",
        )

    st.divider()
    with st.expander("🎯 Target benchmarks", expanded=False):
        st.caption("Design targets for this project, not live results from your data.")
        st.metric("90% PI Coverage", "89-91%")
        st.metric("CRPS Skill Score", "> 0.31")
        st.metric("CQR vs Naive Width", "-18%")


try:
    if uploaded is not None:
        df = _load_uploaded_csv(uploaded)
    elif use_demo:
        df = _load_m4_daily_sample()
    else:
        df = pd.DataFrame()
except Exception as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()


if not df.empty:
    numeric_external = [
        col
        for col in df.columns
        if col not in {"ds", "y"} and pd.api.types.is_numeric_dtype(df[col])
    ]

    try:
        with st.spinner("Running leakage-safe forecasting pipeline..."):
            feat_df = build_features(df, external_cols=numeric_external)

            if len(feat_df) < MIN_FEATURE_ROWS:
                st.warning(
                    f"Only {len(feat_df)} usable rows remain after building lag/rolling "
                    f"features (need at least {MIN_FEATURE_ROWS} for a stable "
                    "train/calibration/test split). Upload a longer series, or add more "
                    "history to your CSV."
                )
                st.stop()

            feature_cols = [col for col in feat_df.columns if col not in {"ds", "y"}]
            X = feat_df[feature_cols].to_numpy(dtype=float)
            y = feat_df["y"].to_numpy(dtype=float)

            X_train, y_train, X_cal, y_cal, X_test, y_test_original = (
                time_ordered_train_cal_test_split(X, y)
            )
            y_test = y_test_original.copy()
            dates_test = feat_df["ds"].to_numpy()[len(y_train) + len(y_cal) :]

            if regime_shock and len(y_test) > 1:
                y_test = y_test + np.linspace(0.0, float(np.std(y_test) * 3.0), len(y_test))

            predictor = _make_predictor(method, alpha=alpha)
            predictor.fit(X_train, y_train, X_cal, y_cal)
            y_hat, lo, hi = predictor.predict(X_test)

            naive = NaiveSeasonalBaseline(season_length=7).fit(y_train)
            naive_hat = naive.predict(len(y_test))
            naive_sigma = np.full(len(y_test), max(float(np.std(y_cal - np.mean(y_train))), 1e-6))
            naive_crps = float(np.mean(crps_gaussian(y_test, naive_hat, naive_sigma)))

            metrics = evaluate_all(y_test, y_hat, lo, hi, alpha=alpha, crps_baseline=naive_crps)
            regime_metrics = coverage_by_regime(y_test, lo, hi)
            horizon_metrics = evaluate_horizons(y_test, y_hat, lo, hi, alpha=alpha)

            _, lo50, hi50 = _predict_interval_at_alpha(predictor, 0.50, X_test)
            _, lo80, hi80 = _predict_interval_at_alpha(predictor, 0.20, X_test)
            _, lo95, hi95 = _predict_interval_at_alpha(predictor, 0.05, X_test)
            _, lo99, hi99 = _predict_interval_at_alpha(predictor, 0.01, X_test)
            predictor.set_alpha(alpha)

            anomalies = anomaly_flags(y_test, lo99, hi99)
            skill = crps_skill_score(metrics["crps"], naive_crps)
    except Exception as exc:
        st.error(
            "Something went wrong while running the pipeline on this data: "
            f"{exc}\n\nTry a longer series, or check that your CSV has a valid date "
            "column and a numeric target column."
        )
        st.stop()

    # -- KPI row, with a coverage status badge relative to the nominal target --
    target_pct = (1 - alpha) * 100
    cov_gap = metrics["coverage"] * 100 - target_pct
    if abs(cov_gap) <= 3:
        badge_class, badge_text = "status-good", "well calibrated"
    elif abs(cov_gap) <= 10:
        badge_class, badge_text = "status-warn", "mildly miscalibrated"
    else:
        badge_class, badge_text = "status-bad", "undercovered" if cov_gap < 0 else "overcovered"

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MAE", f"{metrics['mae']:.4f}")
    col2.metric(
        "Coverage",
        f"{metrics['coverage'] * 100:.1f}%",
        delta=f"{cov_gap:+.1f} pts vs {target_pct:.0f}% target",
        delta_color="off",
    )
    col3.metric("Sharpness", f"{metrics['sharpness']:.4f}")
    col4.metric("Winkler", f"{metrics['winkler']:.4f}")
    col5.metric("CRPS Skill", f"{skill:.3f}")
    st.markdown(
        f'<span class="status-badge {badge_class}">Coverage is {badge_text}</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    st.markdown('<div class="section-title">📊 Fan Chart — Forecast with Uncertainty Bands</div>', unsafe_allow_html=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates_test, y=hi95, fill=None, line_color="rgba(29,158,117,0)", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=dates_test,
            y=lo95,
            fill="tonexty",
            fillcolor="rgba(29,158,117,0.12)",
            line_color="rgba(0,0,0,0)",
            name="95% PI",
        )
    )
    fig.add_trace(go.Scatter(x=dates_test, y=hi80, fill=None, line_color="rgba(29,158,117,0)", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=dates_test,
            y=lo80,
            fill="tonexty",
            fillcolor="rgba(29,158,117,0.22)",
            line_color="rgba(0,0,0,0)",
            name="80% PI",
        )
    )
    fig.add_trace(go.Scatter(x=dates_test, y=hi50, fill=None, line_color="rgba(29,158,117,0)", showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=dates_test,
            y=lo50,
            fill="tonexty",
            fillcolor="rgba(29,158,117,0.35)",
            line_color="rgba(0,0,0,0)",
            name="50% PI",
        )
    )
    fig.add_trace(go.Scatter(x=dates_test, y=y_hat, name="Forecast", line=dict(color="#0F6E56", width=2)))
    fig.add_trace(
        go.Scatter(x=dates_test, y=y_test, name="Actual", line=dict(color="#1a1a1a", width=1.2, dash="dot"))
    )
    fig.add_trace(
        go.Scatter(
            x=dates_test[anomalies],
            y=y_test[anomalies],
            mode="markers",
            marker=dict(color="red", size=8, symbol="x"),
            name="Anomaly (outside 99% PI)",
        )
    )
    fig.update_layout(
        height=430,
        template="plotly_white",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, width='stretch')
    if anomalies.any():
        st.caption(f"🔴 {int(anomalies.sum())} of {len(y_test)} test points fell outside the 99% interval.")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown('<div class="section-title">📐 Reliability Diagram</div>', unsafe_allow_html=True)
        alphas_range = np.linspace(0.05, 0.50, 20)
        empirical_covs = []
        for alpha_value in alphas_range:
            _, lo_tmp, hi_tmp = _predict_interval_at_alpha(predictor, float(alpha_value), X_test)
            empirical_covs.append(coverage(y_test, lo_tmp, hi_tmp))
        predictor.set_alpha(alpha)
        nominal_covs = 1.0 - alphas_range

        fig2 = go.Figure()
        fig2.add_trace(
            go.Scatter(
                x=[0.5, 1.0],
                y=[0.5, 1.0],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Perfect",
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=nominal_covs,
                y=empirical_covs,
                mode="markers",
                marker=dict(color="#1D9E75", size=8),
                name="Model",
            )
        )
        fig2.add_trace(
            go.Scatter(
                x=[1.0 - alpha],
                y=[metrics["coverage"]],
                mode="markers",
                marker=dict(color="#b02a37", size=12, symbol="star"),
                name="Current α",
            )
        )
        fig2.update_layout(
            height=350,
            template="plotly_white",
            xaxis_title="Nominal coverage",
            yaxis_title="Empirical coverage",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig2, width='stretch')

    with col_right:
        st.markdown('<div class="section-title">💰 Cost–Coverage Tradeoff</div>', unsafe_allow_html=True)
        cost_df = cost_coverage_curve(
            y_test, predictor, X_test, holding_cost=holding_cost, stockout_cost=stockout_cost
        )
        fig3 = go.Figure()
        fig3.add_trace(
            go.Scatter(
                x=cost_df["nominal_coverage"],
                y=cost_df["expected_cost"],
                mode="lines+markers",
                line=dict(color="#BA7517"),
                marker=dict(size=7),
                name="Expected cost",
            )
        )
        if cost_df["is_cost_optimal"].any():
            optimal_row = cost_df.loc[cost_df["is_cost_optimal"]].iloc[0]
            fig3.add_trace(
                go.Scatter(
                    x=[optimal_row["nominal_coverage"]],
                    y=[optimal_row["expected_cost"]],
                    mode="markers",
                    marker=dict(color="#0F6E56", size=13, symbol="diamond"),
                    name="Cost-optimal",
                )
            )
        fig3.update_layout(
            height=350,
            template="plotly_white",
            xaxis_title="Coverage level",
            yaxis_title="Expected cost (holding + stockout)",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig3, width='stretch')
        if cost_df["is_cost_optimal"].any():
            optimal_row = cost_df.loc[cost_df["is_cost_optimal"]].iloc[0]
            st.caption(
                f"Cheapest coverage level given current cost assumptions: "
                f"**{optimal_row['nominal_coverage'] * 100:.0f}%** "
                f"(expected cost {optimal_row['expected_cost']:.2f})."
            )

    tab_metrics, tab_regimes, tab_forecast, tab_data = st.tabs(
        ["Full Metrics", "Regimes + Horizons", "Forecast Data", "Input Data"]
    )
    with tab_metrics:
        metrics_df = pd.DataFrame([metrics])
        st.dataframe(metrics_df, width='stretch')
        st.download_button(
            "⬇️ Download metrics as CSV",
            metrics_df.to_csv(index=False).encode("utf-8"),
            file_name="forecast_metrics.csv",
            mime="text/csv",
        )
    with tab_regimes:
        st.dataframe(pd.DataFrame([regime_metrics]), width='stretch')

        horizon_df = pd.DataFrame.from_dict(horizon_metrics, orient="index")
        horizon_df.index.name = "horizon"

        st.markdown(f"**Highlighted horizon: h={horizon}**")
        if horizon in horizon_df.index:
            st.dataframe(
                horizon_df.loc[[horizon]].style.set_properties(**{"background-color": "rgba(29,158,117,0.12)"}),
                width='stretch',
            )
        st.caption("All evaluated horizons:")
        st.dataframe(horizon_df, width='stretch')
    with tab_forecast:
        forecast_df = pd.DataFrame(
            {
                "ds": dates_test,
                "actual": y_test,
                "forecast": y_hat,
                "lower": lo,
                "upper": hi,
                "anomaly": anomalies,
            }
        )
        st.dataframe(forecast_df, width='stretch', height=320)
        st.download_button(
            "⬇️ Download forecast + intervals as CSV",
            forecast_df.to_csv(index=False).encode("utf-8"),
            file_name="forecast_with_intervals.csv",
            mime="text/csv",
        )
    with tab_data:
        st.dataframe(df.tail(200), width='stretch')
else:
    st.info("👈 Upload a CSV file or enable the bundled M4 sample. Format: date_column, target_column.")
    st.markdown(
        """
        **Expected format**
        ```csv
        ds,y
        2015-01-01,1234.5
        2015-01-02,1289.3
        ```
        """
    )