"""Build the forecasting target and the features.

The target is forward (future) realized volatility. Every feature uses only
information known at the close of day t, so the model never peeks ahead.

All volatility numbers are in annualized "vol points" (percent), the same
units as VIX, so a VIX level and a realized vol can be compared directly.

Because the VIX term structure (vix9d, vix3m, vix6m) and VVIX do not go all the
way back to 1990, there are two useful modeling windows:
  - The COMPLETE-CASE frame (build_features): every model feature is present,
    which in practice means from 2011 on (vix9d is the binding series).
  - The VIX-ONLY frame (build_vix_only_frame): only features that exist from
    1990 (VIX level and changes, trailing realized vol, the Parkinson High/Low
    estimator, trailing returns, the VIX minus realized-vol gap). Garman-Klass
    (gk_21) is NOT here: it needs a real Open, which the S&P source only has from
    2008, so it lives only in the 2011+ model frame. This keeps the long history
    for VRP and other statistics.
build_feature_matrix / build_long_frame return the full long matrix with NaNs
so the long history is never silently dropped.
"""

import numpy as np
import pandas as pd

from src.config import HORIZON, TRADING_DAYS

# Natural log of 2, used by the Parkinson and Garman-Klass estimators.
LN2 = np.log(2.0)

# The full model feature list (used by the complete-case frame).
MODEL_FEATURES = [
    "vix",
    "vix_chg_1",
    "vix_chg_5",
    "slope_9d",
    "slope_3m",
    "slope_6m",
    "rv_5",
    "rv_10",
    "rv_21",
    "ret_5",
    "ret_21",
    "gap",
    "park_21",
    "gk_21",
    "vvix",
    "vvix_chg_5",
    "skew",
]

# Features available from 1990 (no term structure, no VVIX). Used for the long
# VIX-only frame for VRP and statistics over the full history. gk_21 is left out
# on purpose: Garman-Klass needs a real Open, which the S&P source only has from
# 2008, so it would be NaN (or wrong) over most of this window. park_21 stays
# because Parkinson uses only High/Low, which are real back to 1990.
VIX_ONLY_FEATURES = [
    "vix",
    "vix_chg_1",
    "vix_chg_5",
    "rv_5",
    "rv_10",
    "rv_21",
    "ret_5",
    "ret_21",
    "gap",
    "park_21",
]


def realized_vol(log_ret, window):
    """Trailing annualized realized volatility over a window ending at day t.

    Uses the sample standard deviation (ddof=1) of the daily log returns in the
    window, annualized by sqrt(252) and scaled to percent. The window ends at t,
    so this only uses returns known by the close of day t.
    """
    return log_ret.rolling(window).std(ddof=1) * np.sqrt(TRADING_DAYS) * 100.0


def parkinson_vol(high, low, window=21):
    """Trailing Parkinson realized volatility over a window ending at day t.

    Uses only the daily high and low ranges, which are known at the close of
    day t. Formula:
      sqrt( (1/(4*ln2)) * mean( ln(High/Low)^2 ) ) * sqrt(252) * 100
    """
    hl = np.log(high / low)
    var_term = (hl ** 2).rolling(window).mean() / (4.0 * LN2)
    return np.sqrt(var_term) * np.sqrt(TRADING_DAYS) * 100.0


def garman_klass_vol(open_, high, low, close, window=21):
    """Trailing Garman-Klass realized volatility over a window ending at day t.

    Uses the daily OHLC, all known at the close of day t. Formula:
      sqrt( mean( 0.5*ln(H/L)^2 - (2*ln2 - 1)*ln(Close/Open)^2 ) )
          * sqrt(252) * 100
    """
    hl = np.log(high / low)
    co = np.log(close / open_)
    daily = 0.5 * hl ** 2 - (2.0 * LN2 - 1.0) * co ** 2
    var_term = daily.rolling(window).mean()
    return np.sqrt(var_term) * np.sqrt(TRADING_DAYS) * 100.0


def forward_realized_vol(log_ret, horizon=HORIZON):
    """Target: annualized realized volatility of the NEXT `horizon` returns.

    For day t we want the std of returns on days t+1 .. t+horizon.
    rolling(horizon).std() at row k covers returns k-horizon+1 .. k. Shifting the
    result back by `horizon` rows lands that window on day t, so the value at
    day t is the std of returns t+1 .. t+horizon. This uses only FUTURE returns.
    The last `horizon` rows become NaN because their future is not available yet.
    """
    future_std = log_ret.rolling(horizon).std(ddof=1).shift(-horizon)
    return future_std * np.sqrt(TRADING_DAYS) * 100.0


def build_feature_matrix(df):
    """Return the raw feature DataFrame (no rows dropped).

    Every feature uses only a window ending at day t, so each row depends on
    data up to and including day t and nothing after it. Warmup rows at the
    start, and rows before a series' real start (vix9d, vvix, ...), are left as
    NaN here; the frame builders decide which rows to keep.
    """
    log_ret = df["log_ret"]
    vix = df["vix"]

    feat = {}

    # VIX level and recent changes (all known at close of day t).
    feat["vix"] = vix
    feat["vix_chg_1"] = vix.diff(1)
    feat["vix_chg_5"] = vix.diff(5)

    # Term structure slopes. A ratio above 1 means the longer tenor is pricier
    # than spot VIX (upward sloping curve). NaN before 2011 (vix9d start).
    feat["slope_9d"] = df["vix9d"] / vix
    feat["slope_3m"] = df["vix3m"] / vix
    feat["slope_6m"] = df["vix6m"] / vix

    # Trailing realized volatility over several windows (ending at day t).
    feat["rv_5"] = realized_vol(log_ret, 5)
    feat["rv_10"] = realized_vol(log_ret, 10)
    feat["rv_21"] = realized_vol(log_ret, 21)

    # Trailing cumulative returns ending at day t.
    feat["ret_5"] = log_ret.rolling(5).sum()
    feat["ret_21"] = log_ret.rolling(21).sum()

    # Gap between implied vol (VIX) and trailing 21 day realized vol.
    feat["gap"] = vix - feat["rv_21"]

    # OHLC range based realized vol estimators (trailing 21 day, ending at t).
    feat["park_21"] = parkinson_vol(df["sp500_high"], df["sp500_low"], 21)
    feat["gk_21"] = garman_klass_vol(
        df["sp500_open"], df["sp500_high"], df["sp500_low"], df["sp500_close"], 21
    )

    # VVIX (vol of vol) level and its 5 day change. NaN before 2006.
    feat["vvix"] = df["vvix"]
    feat["vvix_chg_5"] = df["vvix"].diff(5)

    # SKEW index level (tail risk pricing), available from 1990.
    feat["skew"] = df["skew"]

    return pd.DataFrame(feat, index=df.index)[MODEL_FEATURES]


def _target(df, horizon=HORIZON):
    y = forward_realized_vol(df["log_ret"], horizon)
    y.name = f"target_fwd_rv_{horizon}"
    return y


def build_features(df, horizon=HORIZON):
    """Return (X, y): the COMPLETE-CASE feature matrix and the aligned target.

    Every model feature must be present, so rows before 2011 (where vix9d and
    the other term structure series do not exist yet), the warmup period at the
    start, and the no-future period at the end are all dropped. This is the
    frame the forecasting models use.

    `horizon` is the number of future trading days the realized-vol target looks
    ahead. It defaults to HORIZON (21), so existing callers are unaffected; the
    multi-horizon comparison passes other values (5, 10, 63). The features never
    depend on the horizon, only the target does, so a larger horizon just drops a
    few more rows at the end (where the future is not available yet).
    """
    X = build_feature_matrix(df)
    y = _target(df, horizon)

    combined = X.join(y).dropna()
    X = combined[MODEL_FEATURES]
    y = combined[y.name]
    return X, y


def build_long_frame(df):
    """Return (X, y): the full long feature matrix WITH NaNs and the target.

    Only rows with no target (the no-future tail) are dropped. Every other row
    is kept, NaNs and all, so the long 1990-2026 history is never silently
    dropped. Use this when you want to see the whole matrix; use build_features
    for a clean modeling frame.
    """
    X = build_feature_matrix(df)
    y = _target(df)
    keep = y.notna()
    return X.loc[keep], y.loc[keep]


def build_vix_only_frame(df):
    """Return (X, y): the long frame using only features available from 1990.

    Uses VIX level and changes, trailing realized vol (including the Parkinson
    High/Low estimator), trailing returns and the VIX minus realized-vol gap.
    Garman-Klass (gk_21) is not included: it needs a real Open, which the S&P
    source only has from 2008, so it lives only in the 2011+ model frame. None
    of the features here need the VIX term structure or VVIX, so the frame
    reaches back to 1990 (after the short warmup). Handy for VRP and other
    statistics over the full history.
    """
    X = build_feature_matrix(df)[VIX_ONLY_FEATURES]
    y = _target(df)

    combined = X.join(y).dropna()
    X = combined[VIX_ONLY_FEATURES]
    y = combined[y.name]
    return X, y
