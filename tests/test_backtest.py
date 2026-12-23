"""Tests for the new backtest metrics (Sortino, Calmar, max drawdown) and the
Probabilistic / Deflated Sharpe helpers.

The performance metrics are checked against a tiny return series worked out by
hand, using periods_per_year = 1 so the annualization factor is 1 and the
numbers are exact.
"""

import numpy as np
import pandas as pd

from src import backtest

# Hand series: five per-period net returns.
#   mean   = 0.06
#   std    (ddof=1) = sqrt(0.0670 / 4) = 0.129422
#   sharpe = 0.06 / 0.129422          = 0.463598
#   downside dev = sqrt((0.05^2 + 0.10^2) / 5) = sqrt(0.0025) = 0.05
#   sortino = 0.06 / 0.05             = 1.2
#   equity cumsum = [0.10, 0.05, 0.25, 0.15, 0.30], peak-to-trough DD = -0.10
#   calmar = 0.06 / 0.10              = 0.6
HAND = pd.Series([0.1, -0.05, 0.2, -0.1, 0.15])


def test_performance_metrics_on_known_series():
    stats = backtest.performance(HAND, n_trades=5, periods_per_year=1.0)
    assert np.isclose(stats["mean_payoff"], 0.06)
    assert np.isclose(stats["sharpe"], 0.06 / 0.1294227627)
    assert np.isclose(stats["sortino"], 1.2)
    assert np.isclose(stats["calmar"], 0.6)
    assert np.isclose(stats["max_drawdown"], -0.10)
    assert stats["n"] == 5
    assert stats["n_trades"] == 5


def test_sortino_above_sharpe_when_upside_is_bumpy():
    # With a zero target, the downside deviation ignores the big up moves, so the
    # downside deviation here is smaller than the full std and Sortino > Sharpe.
    stats = backtest.performance(HAND, n_trades=5, periods_per_year=1.0)
    assert stats["sortino"] > stats["sharpe"]


def test_psr_in_unit_interval_and_monotonic():
    # A clearly positive, low-noise series should have a high PSR against 0.
    rng = np.random.default_rng(0)
    series = pd.Series(0.5 + rng.normal(0, 0.1, size=200))
    sr = series.mean() / series.std(ddof=1)
    p0 = backtest.psr(sr, len(series), series.skew(), series.kurt() + 3.0, 0.0)
    assert 0.0 <= p0 <= 1.0
    assert p0 > 0.9
    # A higher benchmark Sharpe can only lower the probability of beating it.
    p_high = backtest.psr(sr, len(series), series.skew(), series.kurt() + 3.0, sr)
    assert p_high < p0


def test_deflated_sharpe_not_above_plain_psr():
    rng = np.random.default_rng(1)
    series = pd.Series(0.3 + rng.normal(0, 0.1, size=200))
    sr = series.mean() / series.std(ddof=1)
    skew, kurt, n = series.skew(), series.kurt() + 3.0, len(series)
    psr0 = backtest.psr(sr, n, skew, kurt, 0.0)
    # Three trials with a spread of Sharpes -> a positive deflation benchmark, so
    # the DSR cannot exceed the plain PSR against zero.
    dsr, sr_star = backtest.deflated_sharpe(sr, n, skew, kurt, [sr, sr * 0.5, sr * 0.2])
    assert sr_star >= 0.0
    assert dsr <= psr0 + 1e-9


def _make_oos(n=147, seed=2):
    """A synthetic pooled OOS frame with the columns the backtest needs."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2016-01-04", periods=n, freq="B")
    vix = pd.Series(rng.uniform(12, 30, size=n), index=idx)
    actual = vix - rng.uniform(-2, 8, size=n)  # realized usually below VIX
    oos = pd.DataFrame(
        {
            "naive": vix,
            "actual": actual,
            "gbt": vix - rng.uniform(0, 4, size=n),
            "har": vix - rng.uniform(0, 4, size=n),
        },
        index=idx,
    )
    close = pd.Series(2000 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n))), index=idx)
    return oos, close


def test_run_metrics_table_shape():
    oos, close = _make_oos()
    train_vrp = pd.Series(np.linspace(1.0, 5.0, 300))
    table, best = backtest.run_metrics(oos, train_vrp, close, save=False)

    assert list(table["strategy"]) == [
        "always_short",
        "timed_vix",
        "timed_har",
        "buy_and_hold",
    ]
    for col in ["sharpe", "sortino", "calmar", "max_drawdown", "mean_payoff", "n", "psr", "dsr"]:
        assert col in table.columns
    # PSR and DSR are reported for exactly one row: the best proxy strategy.
    assert table["psr"].notna().sum() == 1
    assert table["dsr"].notna().sum() == 1
    assert best in {"always_short", "timed_vix", "timed_har"}
