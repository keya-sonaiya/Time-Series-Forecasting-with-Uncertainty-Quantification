import numpy as np
import pandas as pd
import pytest

from src.features import (
    add_calendar_features,
    add_lag_features,
    add_rolling_features,
    build_features,
    time_ordered_train_cal_test_split,
)


def make_frame(n: int = 45) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=n, freq="D"),
            "y": np.arange(n, dtype=float),
        }
    )


def test_calendar_features_are_added():
    df = add_calendar_features(make_frame(3))
    assert {"day_of_week", "month", "week_of_year", "is_weekend", "quarter"}.issubset(df.columns)
    assert df.loc[0, "day_of_week"] == 0
    assert df.loc[0, "month"] == 1


def test_lag_features_use_only_past_values():
    df = add_lag_features(make_frame(6), target_col="y", lags=[1, 3])
    assert np.isnan(df.loc[0, "lag_1"])
    assert df.loc[4, "lag_1"] == 3.0
    assert df.loc[4, "lag_3"] == 1.0


def test_rolling_features_shift_before_rolling():
    df = add_rolling_features(make_frame(6), target_col="y", windows=[3])
    assert np.isnan(df.loc[2, "rolling_mean_3"])
    assert df.loc[3, "rolling_mean_3"] == pytest.approx(np.mean([0.0, 1.0, 2.0]))
    assert df.loc[3, "rolling_max_3"] == 2.0


def test_build_features_drops_only_feature_na_rows():
    df = build_features(make_frame(50), lags=[1, 7], windows=[7])
    assert not df.drop(columns=["y", "ds"]).isna().any().any()
    assert list(df.columns[-2:]) == ["y", "ds"]
    assert df.iloc[0]["ds"] == pd.Timestamp("2024-01-08")


def test_time_ordered_split_preserves_sequence():
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    X_tr, y_tr, X_ca, y_ca, X_te, y_te = time_ordered_train_cal_test_split(X, y)
    assert y_tr[0] == 0 and y_tr[-1] == 69
    assert y_ca[0] == 70 and y_ca[-1] == 84
    assert y_te[0] == 85 and y_te[-1] == 99
