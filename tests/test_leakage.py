"""The key no-lookahead test.

If a feature only uses data up to day t, then computing the feature matrix on
the data truncated at day t must give the exact same row for day t as computing
it on the full dataset. We check this for several days. The target is future
based on purpose and is not part of this check.

The check covers every feature, including the new OHLC range estimators
(Parkinson, Garman-Klass) and the VVIX change, which proves those are leak-safe
too.
"""

import numpy as np
import pandas as pd

from src.features import MODEL_FEATURES, build_feature_matrix
from src.models import garch_block_forecast


def make_df(n=120, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2019-01-01", periods=n, freq="B")
    log_ret = pd.Series(rng.normal(0, 0.01, size=n), index=idx)
    vix = pd.Series(rng.uniform(12, 35, size=n), index=idx)
    close = pd.Series(3000 * np.exp(log_ret.cumsum()), index=idx)
    high = close * (1 + rng.uniform(0.001, 0.02, size=n))
    low = close * (1 - rng.uniform(0.001, 0.02, size=n))
    open_ = low + (high - low) * rng.uniform(0.2, 0.8, size=n)
    return pd.DataFrame(
        {
            "sp500_open": open_,
            "sp500_high": high,
            "sp500_low": low,
            "sp500_close": close,
            "log_ret": log_ret,
            "vix": vix,
            "vix9d": vix * rng.uniform(0.9, 1.0, size=n),
            "vix3m": vix * rng.uniform(1.0, 1.1, size=n),
            "vix6m": vix * rng.uniform(1.05, 1.15, size=n),
            "vvix": pd.Series(rng.uniform(80, 120, size=n), index=idx),
            "skew": pd.Series(rng.uniform(110, 140, size=n), index=idx),
            "dgs3mo": 1.5,
        },
        index=idx,
    )


def test_features_do_not_use_future_data():
    df = make_df()
    full = build_feature_matrix(df)

    # For several days t, recompute features using only rows 0..t and check the
    # day t row matches the full-data row exactly (up to floating point noise).
    for t in [40, 60, 80, 100, 110]:
        truncated = build_feature_matrix(df.iloc[: t + 1])
        full_row = full.iloc[t]
        trunc_row = truncated.iloc[t]
        assert np.allclose(full_row.values, trunc_row.values, equal_nan=True), (
            f"feature row at day {t} changed when future data was removed"
        )


def test_new_ohlc_and_vvix_features_are_leak_safe():
    # Explicitly check the new features column by column at a few days.
    df = make_df()
    full = build_feature_matrix(df)
    new_features = ["park_21", "gk_21", "vvix", "vvix_chg_5"]
    assert all(f in MODEL_FEATURES for f in new_features)
    for t in [40, 70, 100]:
        trunc_row = build_feature_matrix(df.iloc[: t + 1]).iloc[t]
        for f in new_features:
            assert np.isclose(full.iloc[t][f], trunc_row[f], equal_nan=True), (
                f"feature {f} at day {t} changed when future data was removed"
            )


def simulate_garch(n, seed, omega=0.05, alpha=0.1, beta=0.88):
    """Simulate a GARCH(1,1) return series (in percent units) with real
    volatility clustering, so a fitted GARCH actually depends on recent returns.
    iid noise would fit alpha ~ 0 and give flat, return-insensitive forecasts,
    which would not exercise the no-lookahead property we want to test.
    """
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    s2 = omega / (1.0 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.normal()
        s2 = omega + alpha * r[t] ** 2 + beta * s2
    return r


def test_garch_forecast_ignores_future_returns():
    # The GARCH block forecast must be leak-safe: its parameters are fit only on
    # returns strictly before the block, and the forecast at day t only uses
    # returns up to day t. So replacing returns strictly AFTER a cutoff day with
    # garbage must not change the forecasts at the cutoff day or earlier.
    idx = pd.date_range("2005-01-03", periods=800, freq="B")
    returns = pd.Series(simulate_garch(800, seed=7), index=idx)

    block_dates = idx[600:640]
    base = garch_block_forecast(returns, block_dates)

    cutoff_pos = 10
    cutoff = block_dates[cutoff_pos]
    corrupted = returns.copy()
    future_mask = corrupted.index > cutoff
    noise = np.random.default_rng(99).normal(0, 50.0, size=int(future_mask.sum()))
    corrupted.loc[future_mask] = noise
    new = garch_block_forecast(corrupted, block_dates)

    # Forecasts up to and including the cutoff day are unchanged.
    assert np.allclose(base[: cutoff_pos + 1], new[: cutoff_pos + 1])
    # Sanity: corrupting later returns does move at least one later forecast,
    # so the test is actually exercising the forecast and not a no-op.
    assert not np.allclose(base[cutoff_pos + 1 :], new[cutoff_pos + 1 :])
