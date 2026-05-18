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


st.set_page_config(page_title="TS Forecaster + UQ", layout="wide", page_icon="📈")

st.title("📈 Time Series Forecasting + Uncertainty Quantification")
st.caption("Conformal Prediction · CRPS · Winkler Score · Fan Charts")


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
    """Load the first M4 daily series from common local data locations."""
    candidates = [
        PROJECT_ROOT / "data" / "raw" / "Daily-train.csv",
        PROJECT_ROOT / "data" / "Daily-train.csv",
        REPO_ROOT / "data" / "Daily-train.csv",
    ]
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError("Daily-train.csv was not found in project or repo data folders.")

    row = pd.read_csv(path, nrows=1).iloc[0]
    values = pd.to_numeric(row.iloc[1:], errors="coerce").dropna().to_numpy(dtype=float)
    values = values[-max_points:] if len(values) > max_points else values
    dates = pd.date_range("2015-01-01", periods=len(values), freq="D")
    return pd.DataFrame({"ds": dates, "y": values})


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
    horizon = st.selectbox("Forecast horizon", [1, 7, 30], index=0)
    method = st.radio("UQ Method", ["CQR (Adaptive)", "Split Conformal (Fixed)"])
    regime_shock = st.toggle(
        "Inject regime shock",
        value=False,
        help="Simulates a COVID-like step change in test data",
    )
    st.divider()
    st.markdown("**Target metrics**")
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
    with st.spinner("Running leakage-safe forecasting pipeline..."):
        numeric_external = [
            col
            for col in df.columns
            if col not in {"ds", "y"} and pd.api.types.is_numeric_dtype(df[col])
        ]
        feat_df = build_features(df, external_cols=numeric_external)
        feature_cols = [col for col in feat_df.columns if col not in {"ds", "y"}]
        X = feat_df[feature_cols].to_numpy(dtype=float)
        y = feat_df["y"].to_numpy(dtype=float)

        X_train, y_train, X_cal, y_cal, X_test, y_test_original = time_ordered_train_cal_test_split(
            X, y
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

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MAE", f"{metrics['mae']:.4f}")
    col2.metric("Coverage", f"{metrics['coverage'] * 100:.1f}%", delta=f"target {(1-alpha)*100:.0f}%")
    col3.metric("Sharpness", f"{metrics['sharpness']:.4f}")
    col4.metric("Winkler", f"{metrics['winkler']:.4f}")
    col5.metric("CRPS Skill", f"{skill:.3f}")

    st.subheader("📊 Fan Chart — Forecast with Uncertainty Bands")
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
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("📐 Reliability Diagram")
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
        fig2.update_layout(
            height=350,
            template="plotly_white",
            xaxis_title="Nominal coverage",
            yaxis_title="Empirical coverage",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col_right:
        st.subheader("💰 Cost–Coverage Tradeoff")
        cost_df = cost_coverage_curve(y_test, predictor, X_test)
        fig3 = go.Figure()
        fig3.add_trace(
            go.Scatter(
                x=cost_df["nominal_coverage"],
                y=cost_df["expected_cost"],
                mode="lines+markers",
                line=dict(color="#BA7517"),
                marker=dict(size=7),
            )
        )
        fig3.update_layout(
            height=350,
            template="plotly_white",
            xaxis_title="Coverage level",
            yaxis_title="Expected inventory cost",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig3, use_container_width=True)

    tab_metrics, tab_regimes, tab_data = st.tabs(["Full Metrics", "Regimes + Horizons", "Data"])
    with tab_metrics:
        st.dataframe(pd.DataFrame([metrics]), use_container_width=True)
    with tab_regimes:
        st.markdown(f"Selected horizon: **h={horizon}**")
        st.dataframe(pd.DataFrame([regime_metrics]), use_container_width=True)
        horizon_df = pd.DataFrame.from_dict(horizon_metrics, orient="index")
        horizon_df.index.name = "horizon"
        st.dataframe(horizon_df, use_container_width=True)
    with tab_data:
        st.dataframe(df.tail(200), use_container_width=True)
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
