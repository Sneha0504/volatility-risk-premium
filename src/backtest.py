"""Variance-swap-style backtest of a short-volatility timing signal.

The proxy. For each non-overlapping 21-day period starting at day t:
  implied variance  = VIX[t] squared
  realized variance = (realized vol over the next 21 days) squared
  short-variance payoff = implied variance minus realized variance
The payoff is positive when implied vol was higher than what the market
delivered, which is the volatility risk premium being harvested.

This is a PROXY, not a tradable option P&L. A real short-variance position would
trade a strip of options and face margin, gaps and liquidity. We use it only to
see whether the premium is there and whether timing it with the model helps.

Return units. A payoff is a difference of variances (in vol-points squared). To
turn it into a "return" we divide by a fixed notional SCALE. Sharpe and the
shape of the equity curve do not depend on SCALE; only the stated level of the
annualized return does, so treat that level as a proxy, not a real P&L.

Two strategies, both net of transaction costs:
  A "always short": take the payoff every period.
  B "timed":        short only when the ex-ante VRP (VIX minus the model
                    forecast) at the start of the period is above a threshold.
                    The threshold comes ONLY from the training window that sits
                    before the out-of-sample periods: it is the mean ex-post VRP
                    (VIX minus the realized vol that followed) over the training
                    days. We never look at the out-of-sample periods to set it.
                    Every out-of-sample period is then scored with that one
                    fixed threshold.
"""

import math
import os

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import HORIZON, TRADING_DAYS

# Fixed proxy notional so a payoff can be read as a return. 400 is a 20-vol
# strike squared, a round middle-of-the-road variance level for this sample.
SCALE = 400.0

# Periods per year for annualizing (about 12 non-overlapping 21-day blocks).
PERIODS_PER_YEAR = TRADING_DAYS / HORIZON

# Default transaction cost: 5 basis points of notional, charged when a short is
# opened. In return units that is COST_BPS / 10000.
DEFAULT_COST_BPS = 5.0


def build_periods(oos):
    """Cut the out-of-sample rows into non-overlapping 21-day periods.

    `oos` has the walk-forward predictions. Its `naive` column is the VIX level
    at day t and its `actual` column is the realized vol over the next 21 days,
    so each period is fully described by the row at its start.
    """
    starts = list(range(0, len(oos), HORIZON))
    rows = oos.iloc[starts]

    periods = pd.DataFrame(index=rows.index)
    periods["vix"] = rows["naive"].to_numpy()
    periods["realized_vol"] = rows["actual"].to_numpy()
    periods["forecast"] = rows["gbt"].to_numpy()
    periods["forecast_har"] = rows["har"].to_numpy()
    periods["payoff"] = periods["vix"] ** 2 - periods["realized_vol"] ** 2
    periods["gross_return"] = periods["payoff"] / SCALE
    # Ex-ante VRP signals, known at the start of the period. The first uses the
    # GBT forecast (the model VRP), the second uses the HAR forecast. Both are in
    # vol-point units, so the training VRP threshold applies to both the same way.
    periods["vrp_signal"] = periods["vix"] - periods["forecast"]
    periods["vrp_signal_har"] = periods["vix"] - periods["forecast_har"]
    return periods


def performance(net_returns, n_trades, periods_per_year=PERIODS_PER_YEAR):
    """Summary stats for a series of per-period net returns.

    `periods_per_year` sets the annualization. The volatility strategies use
    PERIODS_PER_YEAR (about 12 non-overlapping 21-day blocks a year); the daily
    buy-and-hold benchmark passes TRADING_DAYS instead, so each series is
    annualized at its own frequency.

    Adds Sortino (annualized return over the annualized downside deviation),
    Calmar (annualized return over the absolute max drawdown) and the mean
    per-observation payoff alongside the existing Sharpe and max drawdown. All
    drawdowns use the additive cumulative-return equity curve, the same
    convention as the rest of the backtest.
    """
    net_returns = pd.Series(net_returns)
    ann_return = net_returns.mean() * periods_per_year
    ann_vol = net_returns.std(ddof=1) * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Downside deviation: root-mean-square of the returns that fall below a zero
    # target, annualized the same way as ann_vol. Sortino penalizes only losses.
    downside = net_returns.clip(upper=0.0)
    downside_dev = np.sqrt((downside**2).mean()) * np.sqrt(periods_per_year)
    sortino = ann_return / downside_dev if downside_dev > 0 else np.nan

    equity = net_returns.cumsum()
    drawdown = equity - equity.cummax()
    max_drawdown = drawdown.min()
    calmar = ann_return / abs(max_drawdown) if max_drawdown < 0 else np.nan

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "mean_payoff": net_returns.mean(),
        "n": len(net_returns),
        "n_trades": int(n_trades),
    }


def always_short_returns(periods, cost_bps=DEFAULT_COST_BPS):
    """Strategy A: short every period, net of cost."""
    cost = cost_bps / 10000.0
    return periods["gross_return"] - cost


def timed_returns(periods, threshold, cost_bps=DEFAULT_COST_BPS):
    """Strategy B: short only when the ex-ante VRP (GBT signal) beats the
    threshold.

    Returns (net_return_series, n_trades, position_series).
    """
    return timed_returns_signal(periods, periods["vrp_signal"], threshold, cost_bps)


def timed_returns_signal(periods, signal, threshold, cost_bps=DEFAULT_COST_BPS):
    """Short only on periods where an ex-ante `signal` beats `threshold`.

    `signal` is any per-period ex-ante VRP series (VIX minus a forecast), known
    at the start of the period. This is the shared engine behind both timed
    strategies: timed_vix passes the GBT-forecast VRP, timed_har passes the
    HAR-forecast VRP. Returns (net_return_series, n_trades, position_series).
    """
    cost = cost_bps / 10000.0
    position = (signal > threshold).astype(int)
    net = position * periods["gross_return"] - position * cost
    return net, int(position.sum()), position


def buy_and_hold_returns(sp500_close, start_date, end_date):
    """Daily buy-and-hold returns of the S&P 500 price index over the OOS span.

    This is a PRICE-ONLY benchmark: it uses the S&P 500 price series, so it
    ignores dividends and is not a total-return number. It gives the volatility
    strategies a plain long-the-index baseline to compare against. Returns the
    daily simple returns between start_date and end_date (inclusive).
    """
    px = sp500_close.loc[start_date:end_date]
    return px.pct_change().dropna()


def psr(sr_hat, n, skew, kurt, sr_benchmark=0.0):
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012).

    Probability that the true (per-period) Sharpe ratio exceeds sr_benchmark,
    given n observations and the sample skewness and kurtosis of the returns:

      PSR = Phi( (SR_hat - SR*) * sqrt(n - 1)
                 / sqrt(1 - skew*SR_hat + ((kurt - 1) / 4) * SR_hat^2) )

    SR_hat and SR* are NON-annualized (per-period) Sharpe ratios and kurt is the
    full (non-excess) kurtosis, so a normal series has skew 0 and kurt 3.
    """
    denom = math.sqrt(1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * sr_hat**2)
    z = (sr_hat - sr_benchmark) * math.sqrt(n - 1) / denom
    return float(norm.cdf(z))


def deflated_sharpe(sr_hat, n, skew, kurt, sr_trials):
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    The DSR is the PSR measured against a deflated benchmark SR*_0 instead of 0.
    SR*_0 is the Sharpe we would expect the BEST of N independent trials to show
    by luck alone, given the spread of Sharpes across the trials:

      SR*_0 = sqrt(Var(SR_trials)) * ( (1 - g) * Z^-1(1 - 1/N)
                                       + g * Z^-1(1 - 1/(N*e)) )

    where g is the Euler-Mascheroni constant and Z^-1 is the inverse normal CDF.
    `sr_trials` are the per-period Sharpe estimates of all N strategy variants we
    tried. Returns (dsr, sr_star). With only a few variants N is small, so the
    deflation is modest; we report it honestly rather than inflate N.
    """
    gamma = 0.5772156649015329  # Euler-Mascheroni constant
    # A strategy that never trades has a flat (zero-variance) return series and no
    # defined Sharpe; drop those so one idle variant does not blank out the DSR.
    valid = [s for s in sr_trials if np.isfinite(s)]
    n_trials = len(valid)
    if n_trials < 2:
        # Not enough trials to estimate the spread, so there is nothing to deflate
        # against: the DSR falls back to the plain PSR (benchmark 0).
        return psr(sr_hat, n, skew, kurt, sr_benchmark=0.0), 0.0
    sr_var = float(np.var(valid, ddof=1))
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    sr_star = math.sqrt(sr_var) * ((1.0 - gamma) * z1 + gamma * z2)
    return psr(sr_hat, n, skew, kurt, sr_benchmark=sr_star), sr_star


def _per_period_sharpe(net_returns):
    """Non-annualized Sharpe of a return series (mean / std), for PSR/DSR."""
    sd = net_returns.std(ddof=1)
    return net_returns.mean() / sd if sd > 0 else np.nan


def run(oos, train_vrp, save=True):
    """Run both strategies and the sensitivity grid.

    `train_vrp` is the ex-post VRP (VIX minus realized vol) over the training
    window that precedes the out-of-sample periods. Its mean is the timing
    threshold and its quantiles feed the sensitivity grid, so no scored period
    is ever used to pick the threshold.

    Returns (results_table, sensitivity_table, equity_curves, threshold).
    """
    periods = build_periods(oos)
    threshold = train_vrp.mean()

    # Headline comparison at the default cost.
    short_net = always_short_returns(periods)
    timed_net, timed_trades, _ = timed_returns(periods, threshold)

    results = pd.DataFrame(
        {
            "always_short": performance(short_net, n_trades=len(periods)),
            "timed": performance(timed_net, n_trades=timed_trades),
        }
    ).T
    results["n_periods"] = len(periods)
    results.index.name = "strategy"

    # Sensitivity grid: costs crossed with a few thresholds (quantiles of the
    # training VRP) plus an always-short row at each cost for a like-for-like
    # comparison. Every threshold comes from the training window only.
    cost_grid = [0.0, 5.0, 10.0, 20.0]
    threshold_grid = {
        "q25": train_vrp.quantile(0.25),
        "q50": train_vrp.quantile(0.50),
        "mean": train_vrp.mean(),
        "q75": train_vrp.quantile(0.75),
    }

    sens_rows = []
    for cost_bps in cost_grid:
        # Always-short benchmark at this cost level.
        net = always_short_returns(periods, cost_bps=cost_bps)
        stats = performance(net, n_trades=len(periods))
        sens_rows.append(
            {
                "cost_bps": cost_bps,
                "threshold": "always_short",
                "threshold_value": np.nan,
                "sharpe": stats["sharpe"],
                "ann_return": stats["ann_return"],
                "n_trades": stats["n_trades"],
            }
        )
        for label, thr in threshold_grid.items():
            net, trades, _ = timed_returns(periods, thr, cost_bps=cost_bps)
            stats = performance(net, n_trades=trades)
            sens_rows.append(
                {
                    "cost_bps": cost_bps,
                    "threshold": label,
                    "threshold_value": round(thr, 3),
                    "sharpe": stats["sharpe"],
                    "ann_return": stats["ann_return"],
                    "n_trades": stats["n_trades"],
                }
            )
    sensitivity = pd.DataFrame(sens_rows)

    # Equity curves (cumulative net returns) for the plot.
    equity = pd.DataFrame(
        {
            "always_short": short_net.cumsum(),
            "timed": timed_net.cumsum(),
        },
        index=periods.index,
    )

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        results.round(4).to_csv(os.path.join(tables_dir, "backtest_results.csv"))
        sensitivity.round(4).to_csv(
            os.path.join(tables_dir, "sensitivity.csv"), index=False
        )

    return results, sensitivity, equity, threshold


# The timing strategy variants we compare (not counting the buy-and-hold
# benchmark, which is a different asset). Used as N for the Deflated Sharpe.
STRATEGY_VARIANTS = ["always_short", "timed_vix", "timed_har"]


def run_metrics(oos, train_vrp, sp500_close, save=True):
    """Build the richer backtest_metrics.csv table.

    Four strategies: always_short and the two timed variants on the variance-swap
    proxy (annualized at PERIODS_PER_YEAR), plus a daily price-only buy-and-hold
    S&P baseline (annualized at TRADING_DAYS). Both timed signals use the same
    training-only threshold (the mean ex-post VRP over the training window,
    purged by HORIZON), so no scored period helps pick it.

    For the best proxy strategy by Sharpe we also report the Probabilistic Sharpe
    Ratio (against a benchmark Sharpe of 0) and the Deflated Sharpe Ratio (which
    deflates for having tried several variants). Returns the metrics DataFrame.
    """
    periods = build_periods(oos)
    threshold = train_vrp.mean()

    short_net = always_short_returns(periods)
    vix_net, vix_trades, _ = timed_returns_signal(
        periods, periods["vrp_signal"], threshold
    )
    har_net, har_trades, _ = timed_returns_signal(
        periods, periods["vrp_signal_har"], threshold
    )
    bh_net = buy_and_hold_returns(sp500_close, oos.index[0], oos.index[-1])

    strat_returns = {
        "always_short": (short_net, len(periods), PERIODS_PER_YEAR),
        "timed_vix": (vix_net, vix_trades, PERIODS_PER_YEAR),
        "timed_har": (har_net, har_trades, PERIODS_PER_YEAR),
        "buy_and_hold": (bh_net, len(bh_net), TRADING_DAYS),
    }

    rows = []
    for name, (net, trades, ppy) in strat_returns.items():
        stats = performance(net, n_trades=trades, periods_per_year=ppy)
        rows.append(
            {
                "strategy": name,
                "sharpe": stats["sharpe"],
                "sortino": stats["sortino"],
                "calmar": stats["calmar"],
                "max_drawdown": stats["max_drawdown"],
                "mean_payoff": stats["mean_payoff"],
                "n": stats["n"],
                "psr": np.nan,
                "dsr": np.nan,
            }
        )
    table = pd.DataFrame(rows)

    # Pick the best PROXY strategy by Sharpe (the buy-and-hold benchmark trades a
    # different asset at a different frequency, so it is not a fair pick for the
    # multiple-testing haircut). Report PSR and DSR for that best variant.
    variant_sharpes = {
        "always_short": performance(short_net, len(periods))["sharpe"],
        "timed_vix": performance(vix_net, vix_trades)["sharpe"],
        "timed_har": performance(har_net, har_trades)["sharpe"],
    }
    # Treat an undefined (idle-strategy) Sharpe as the worst possible, so the best
    # pick is always a strategy that actually traded.
    best = max(
        variant_sharpes,
        key=lambda k: variant_sharpes[k] if np.isfinite(variant_sharpes[k]) else -np.inf,
    )
    best_net = pd.Series({"always_short": short_net, "timed_vix": vix_net, "timed_har": har_net}[best])

    sr_pp = _per_period_sharpe(best_net)
    skew = float(best_net.skew())
    kurt = float(best_net.kurt()) + 3.0  # pandas .kurt() is EXCESS kurtosis
    n_obs = len(best_net)
    psr_val = psr(sr_pp, n_obs, skew, kurt)

    # Per-period Sharpes of all variants tried, for the DSR deflation.
    sr_trials = [
        _per_period_sharpe(short_net),
        _per_period_sharpe(vix_net),
        _per_period_sharpe(har_net),
    ]
    dsr_val, _ = deflated_sharpe(sr_pp, n_obs, skew, kurt, sr_trials)

    table.loc[table["strategy"] == best, "psr"] = psr_val
    table.loc[table["strategy"] == best, "dsr"] = dsr_val

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(
            os.path.join(tables_dir, "backtest_metrics.csv"), index=False
        )

    return table, best
