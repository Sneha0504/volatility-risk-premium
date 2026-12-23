"""Tests for the multi-horizon forward realized volatility target.

The forecasting comparison runs at horizons 5, 10, 21 and 63 trading days. These
tests check that the horizon-parametrized target has the right shape (the last
`horizon` rows are NaN because their future is not available yet) and that it is
still future-only / no-lookahead at a NEW horizon: changing a past return must
not move the target, changing a future return inside the window must.
"""

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.features import forward_realized_vol


def make_returns(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.01, size=n))


def manual_target(returns, t, horizon):
    """Std of returns t+1 .. t+horizon, annualized to vol points."""
    window = returns.iloc[t + 1 : t + 1 + horizon]
    return window.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100.0


def test_target_matches_manual_each_horizon():
    returns = make_returns()
    for horizon in [5, 10, 21, 63]:
        target = forward_realized_vol(returns, horizon)
        for t in [0, 20, 50, 100]:
            assert np.isclose(target.iloc[t], manual_target(returns, t, horizon))


def test_last_rows_are_nan_each_horizon():
    returns = make_returns(n=150)
    for horizon in [5, 10, 21, 63]:
        target = forward_realized_vol(returns, horizon)
        # The final `horizon` rows have no future, so the target is NaN there.
        assert target.iloc[-horizon:].isna().all()
        # The row just before has a full future window, so it is not NaN.
        assert not np.isnan(target.iloc[-horizon - 1])


def test_no_lookahead_for_new_horizon():
    # Truncation / no-lookahead check at a NEW horizon (63 days).
    horizon = 63
    returns = make_returns()
    t = 80
    base = forward_realized_vol(returns, horizon).iloc[t]

    # Changing a PAST return (day t, outside t+1..t+horizon) must not move it.
    past = returns.copy()
    past.iloc[t] = past.iloc[t] + 0.05
    assert np.isclose(forward_realized_vol(past, horizon).iloc[t], base)

    # Changing a FUTURE return inside the window must move it.
    future = returns.copy()
    future.iloc[t + 30] = future.iloc[t + 30] + 0.05
    assert not np.isclose(forward_realized_vol(future, horizon).iloc[t], base)


def test_longer_horizon_drops_more_rows():
    # build_features drops the no-future tail, so a longer horizon keeps fewer
    # rows. Use a synthetic dataset with every feature column present.
    rng = np.random.default_rng(5)
    n = 400
    idx = pd.date_range("2015-01-01", periods=n, freq="B")
    log_ret = pd.Series(rng.normal(0, 0.01, size=n), index=idx)
    close = pd.Series(3000 * np.exp(log_ret.cumsum()), index=idx)
    high = close * (1 + rng.uniform(0.001, 0.02, size=n))
    low = close * (1 - rng.uniform(0.001, 0.02, size=n))
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=n)
    vix = pd.Series(rng.uniform(12, 35, size=n), index=idx)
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
            "vix6m": vix * 1.1,
            "vvix": pd.Series(rng.uniform(80, 120, size=n), index=idx),
            "skew": pd.Series(rng.uniform(110, 140, size=n), index=idx),
        },
        index=idx,
    )

    from src.features import build_features

    _, y5 = build_features(df, horizon=5)
    _, y63 = build_features(df, horizon=63)
    # A 63-day horizon loses about 58 more future rows than a 5-day horizon.
    assert len(y5) - len(y63) == 63 - 5
