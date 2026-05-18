# ts-uq-forecaster

Production-grade time-series forecasting with uncertainty quantification using conformal prediction. The project is built around calibrated prediction intervals, proper scoring rules, and business-facing diagnostics instead of point forecast metrics alone.

## What Makes This Different

- Chronological train/calibration/test split: 70% -> 15% -> 15%
- Expanding-window validation helpers with a minimum of 5 folds
- Leakage-safe lag and rolling features; every rolling feature uses `shift(1)`
- Split conformal prediction with the finite-sample `+1` quantile correction
- Conformalized Quantile Regression for adaptive interval widths
- Proper scoring rules: CRPS and Winkler score
- Coverage and sharpness diagnostics by horizon and by stable/volatile regimes
- Streamlit dashboard with fan chart, reliability diagram, anomaly flags, and inventory cost curve
- FastAPI endpoint for serving serialized conformal predictors

## Project Structure

```text
.
|-- data/
|   `-- download_data.py
|-- src/
|   |-- __init__.py
|   |-- features.py
|   |-- models.py
|   |-- conformal.py
|   |-- scoring.py
|   |-- validate.py
|   `-- business.py
|-- notebooks/
|   `-- walkthrough.ipynb
|-- app/
|   `-- streamlit_app.py
|-- api/
|   |-- main.py
|   `-- schemas.py
|-- tests/
|   |-- test_features.py
|   |-- test_conformal.py
|   `-- test_scoring.py
|-- Dockerfile
|-- docker-compose.yml
|-- requirements.txt
`-- README.md
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
streamlit run app/streamlit_app.py
```

The Streamlit app can use an uploaded two-column CSV (`ds,y`) or the M4 daily data already present in the repo-level `data/` folder.

## Data

To download the M4 daily dataset into this project:

```bash
python data/download_data.py
```

The raw M4 daily train file stores one series per row. The dashboard reads the first daily series and creates a reproducible daily index for demo use.

For manual dashboard uploads, use:

```text
data/sample_m4_daily_upload.csv
```

That file is a two-column `ds,y` CSV created from the first M4 daily series.

## Modeling Workflow

1. Build calendar, lag, and rolling features with no target leakage.
2. Split in chronological order: train, calibration, test.
3. Fit a point model or quantile models only on the training split.
4. Use the calibration split only to compute conformal scores.
5. Evaluate on the untouched test split with MAE, RMSE, MAPE, CRPS, Winkler, coverage, and sharpness.
6. Report reliability and stable/volatile coverage so interval validity is visible.

## Metrics Guide

This project reports point accuracy, distribution quality, interval quality, and business diagnostics. The point is not to make MAE disappear; the point is to show what MAE cannot see.

| Metric | Better | Why it exists |
| --- | --- | --- |
| MAE | Lower | Average absolute point forecast error in the original target units. It is easy to explain and less dominated by outliers than RMSE. |
| RMSE | Lower | Root mean squared error. It penalizes large misses more heavily, which matters when rare big forecast errors are operationally expensive. |
| MAPE | Lower | Mean absolute percentage error. It makes error scale-relative, which helps compare series with different magnitudes. Use care when actual values are near zero. |
| CRPS | Lower | Continuous Ranked Probability Score. This is a proper scoring rule for the full predictive distribution, not only the point forecast. It rewards forecasts that are both calibrated and sharp. |
| CRPS Skill Score | Higher | `1 - CRPS_model / CRPS_naive`. Positive means the model beats the seasonal naive baseline on probabilistic forecast quality. |
| Winkler Score | Lower | Interval score that penalizes wide intervals and adds a large penalty when the true value falls outside the interval. It prevents a model from winning by making intervals uselessly wide. |
| Coverage | Near nominal | Fraction of actual values inside the prediction interval. For alpha `0.1`, nominal coverage is `90%`. Low coverage means intervals are overconfident. |
| Sharpness | Lower, if coverage holds | Mean prediction interval width. Sharpness is only good when coverage is acceptable; narrow but undercovered intervals are not useful. |
| Stable vs volatile coverage | Balanced | Coverage split by low-volatility and high-volatility periods. This checks whether uncertainty adapts instead of only working in calm periods. |
| Horizon metrics | Stable across h | Metrics at `h=1`, `h=7`, and `h=30` show how forecast quality changes as the planning horizon grows. |
| Reliability diagram | On diagonal | Plots nominal coverage vs empirical coverage across alpha values. It makes calibration failures visible immediately. |

## Demo Output Metrics

These metrics are from the current serialized demo model at `models/cqr_model.pkl`.

Run context:

- Model: `CQRPredictor(alpha=0.1)`, nominal 90% prediction interval
- Data: first series from repo-level `data/Daily-train.csv`
- Demo window: last 650 observations converted to daily `ds,y`
- Split after feature construction: train `434`, calibration `93`, test `93`
- Naive baseline CRPS: `168.8165`

Core test metrics:

| Metric | Value | Interpretation |
| --- | ---: | --- |
| MAE | 208.5590 | Average point forecast miss is about 208.56 target units. |
| RMSE | 210.1946 | Large misses are only slightly worse than MAE here, so errors are fairly consistent in size. |
| MAPE | 10.5684% | Average absolute percentage error is about 10.57%. |
| CRPS | 142.4918 | Probabilistic forecast quality in target units. Lower is better. |
| CRPS Skill Score | 0.1559 | CQR improves CRPS by about 15.59% versus the seasonal naive baseline. |
| Coverage | 0.6344 | The nominal 90% interval covered 63.44% of test actuals, indicating undercoverage on this demo series. |
| Sharpness | 419.7371 | Average prediction interval width. |
| Winkler | 609.1571 | Interval score combines width plus penalties for missed actuals. |

Regime diagnostics:

| Regime metric | Value |
| --- | ---: |
| Stable coverage | 0.6232 |
| Volatile coverage | 0.6667 |
| Stable sharpness | 418.2323 |
| Volatile sharpness | 424.0633 |

Horizon diagnostics:

| Horizon | MAE | RMSE | MAPE | CRPS | Coverage | Sharpness | Winkler |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 | 214.8321 | 214.8321 | 10.8392% | 148.9998 | 0.0000 | 408.4430 | 620.6553 |
| h=7 | 215.2107 | 215.5754 | 10.8820% | 148.0489 | 0.2857 | 420.3878 | 560.6430 |
| h=30 | 204.1700 | 204.6440 | 10.3849% | 137.9816 | 0.7000 | 422.3445 | 462.4982 |

The important readout is that the model beats the naive baseline on CRPS, but its 90% intervals are undercovered on this specific demo series. That is why this project includes reliability diagrams, stable/volatile coverage, and Winkler score instead of stopping at MAE.

## Conformal Details

Split conformal uses absolute residuals on the calibration split:

```python
level = ceil((1 - alpha) * (n + 1)) / n
qhat = quantile(abs(y_cal - yhat_cal), clip(level, 0, 1))
```

CQR uses the required conformity score:

```python
score = max(q_lo - y, y - q_hi)
```

The implementation uses the higher order statistic for finite-sample coverage behavior.

## API

The API expects a serialized predictor at `models/cqr_model.pkl` by default. A demo model artifact can be created by training on the local M4 daily sample and saving a `CQRPredictor` with pickle.

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Forecast request:

```bash
python - <<'PY'
import json
import urllib.request
import pandas as pd

dates = pd.date_range("2025-01-01", periods=40, freq="D").strftime("%Y-%m-%d").tolist()
values = [100.0 + i * 0.5 for i in range(40)]
payload = {"dates": dates, "values": values, "alpha": 0.1}
body = json.dumps(payload).encode("utf-8")
request = urllib.request.Request(
    "http://localhost:8000/forecast",
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
print(urllib.request.urlopen(request, timeout=30).read().decode("utf-8"))
PY
```

Use at least 31 observations so lag and rolling features can be constructed.

## Docker

```bash
docker compose up --build
```

Services:

- Streamlit: `http://localhost:8501`
- FastAPI: `http://localhost:8000`

## Testing

```bash
python -m pytest
```

The tests verify:

- Calendar, lag, and rolling features are leakage-safe
- Chronological splitting preserves temporal order
- Split conformal uses the finite-sample `+1` quantile rule
- CQR produces adaptive interval widths
- CRPS, Winkler, coverage, sharpness, regime metrics, and horizon reports are present
