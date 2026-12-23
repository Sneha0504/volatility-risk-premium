"""Tests for the forward realized volatility target.

The target at day t must equal the std of the NEXT 21 returns (t+1..t+21) and
must not depend on any return on or before day t.
"""

import numpy as np
import pandas as pd

from src.config import TRADING_DAYS
from src.features import forward_realized_vol

HORIZON = 21


def make_returns(n=100, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0, 0.01, size=n))


def manual_target(returns, t, horizon=HORIZON):
    """Std of returns t+1 .. t+horizon, annualized to vol points."""
    window = returns.iloc[t + 1 : t + 1 + horizon]
    return window.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100.0


def test_target_matches_manual():
    returns = make_returns()
    target = forward_realized_vol(returns)
    for t in [0, 10, 25, 50]:
        assert np.isclose(target.iloc[t], manual_target(returns, t))


def test_last_rows_are_nan():
    # The final `horizon` rows have no future, so the target is NaN there.
    returns = make_returns(n=60)
    target = forward_realized_vol(returns)
    assert target.iloc[-HORIZON:].isna().all()
    assert not np.isnan(target.iloc[-HORIZON - 1])


def test_future_return_changes_target_past_does_not():
    returns = make_returns()
    t = 40
    base = forward_realized_vol(returns).iloc[t]

    # Changing a PAST return (day t, which is outside t+1..t+21) must not move
    # the target at day t.
    past = returns.copy()
    past.iloc[t] = past.iloc[t] + 0.05
    changed_past = forward_realized_vol(past).iloc[t]
    assert np.isclose(changed_past, base)

    # Changing a FUTURE return (inside the window) must move the target.
    future = returns.copy()
    future.iloc[t + 5] = future.iloc[t + 5] + 0.05
    changed_future = forward_realized_vol(future).iloc[t]
    assert not np.isclose(changed_future, base)
