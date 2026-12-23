"""Tests for the feature calculations.

Checks that a trailing realized vol feature and the term structure slopes match
a manual calculation on a small synthetic dataset.
"""

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.features import (
    LN2,
    build_features,
    garman_klass_vol,
    parkinson_vol,
    realized_vol,
)


def make_df(n=80, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    log_ret = pd.Series(rng.normal(0, 0.01, size=n), index=idx)
    vix = pd.Series(rng.uniform(12, 30, size=n), index=idx)
    close = pd.Series(3000 * np.exp(log_ret.cumsum()), index=idx)
    # Build a plausible OHLC around the close so the range estimators work.
    high = close * (1 + rng.uniform(0.001, 0.02, size=n))
    low = close * (1 - rng.uniform(0.001, 0.02, size=n))
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=n)
    df = pd.DataFrame(
        {
            "sp500_open": open_,
            "sp500_high": high,
            "sp500_low": low,
            "sp500_close": close,
            "log_ret": log_ret,
            "vix": vix,
            "vix9d": vix * 0.95,
            "vix3m": vix * 1.05,
            "vix6m": vix * 1.10,
            "vvix": pd.Series(rng.uniform(80, 120, size=n), index=idx),
            "skew": pd.Series(rng.uniform(110, 140, size=n), index=idx),
            "dgs3mo": 1.5,
        },
        index=idx,
    )
    return df


def test_trailing_rv_matches_manual():
    df = make_df()
    rv21 = realized_vol(df["log_ret"], 21)
    t = 50
    window = df["log_ret"].iloc[t - 20 : t + 1]  # 21 returns ending at day t
    expected = window.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100.0
    assert np.isclose(rv21.iloc[t], expected)


def test_slopes_match_ratio():
    df = make_df()
    X, _ = build_features(df)
    # slope_9d should be vix9d / vix on the same date.
    date = X.index[5]
    expected = df.loc[date, "vix9d"] / df.loc[date, "vix"]
    assert np.isclose(X.loc[date, "slope_9d"], expected)
    expected_3m = df.loc[date, "vix3m"] / df.loc[date, "vix"]
    assert np.isclose(X.loc[date, "slope_3m"], expected_3m)


def test_gap_is_vix_minus_rv21():
    df = make_df()
    X, _ = build_features(df)
    date = X.index[10]
    assert np.isclose(X.loc[date, "gap"], X.loc[date, "vix"] - X.loc[date, "rv_21"])


def test_parkinson_matches_hand_computation():
    # Tiny OHLC frame where the Parkinson value is computed by hand.
    high = pd.Series([11.0, 12.0, 13.0])
    low = pd.Series([10.0, 10.0, 11.0])
    pk = parkinson_vol(high, low, window=3)
    hl_sq = np.log(high / low) ** 2
    expected = (
        np.sqrt(hl_sq.mean() / (4.0 * LN2)) * np.sqrt(TRADING_DAYS) * 100.0
    )
    assert np.isclose(pk.iloc[-1], expected)
    # Not enough data for the first two rows (window of 3).
    assert pk.iloc[:2].isna().all()


def test_garman_klass_matches_hand_computation():
    open_ = pd.Series([10.0, 11.0, 12.0])
    high = pd.Series([11.0, 12.0, 13.0])
    low = pd.Series([10.0, 10.0, 11.0])
    close = pd.Series([10.5, 11.5, 12.5])
    gk = garman_klass_vol(open_, high, low, close, window=3)
    hl = np.log(high / low)
    co = np.log(close / open_)
    daily = 0.5 * hl ** 2 - (2.0 * LN2 - 1.0) * co ** 2
    expected = np.sqrt(daily.mean()) * np.sqrt(TRADING_DAYS) * 100.0
    assert np.isclose(gk.iloc[-1], expected)
