# Volatility Risk Premium Analysis

## The question

Are S&P 500 index options systematically overpriced relative to the volatility
that actually shows up afterward? The volatility risk premium (VRP) is the idea
that implied volatility (what options markets charge, summarized by the VIX)
tends to sit above the realized volatility that follows. This project measures
that gap, tests whether it is statistically real, forecasts forward realized
volatility with several models, and tests a short-volatility timing signal built
on those forecasts.

The honest headline, from the real runs: the premium is real and significant, a
classical GARCH model is the best forecaster (gradient boosting is not), and
timing the short does not beat always shorting.

An interactive dashboard of these results is at
[`docs/index.html`](docs/index.html) (built by `scripts/build_dashboard.py` from
the result tables), and a short written write-up is at
[`docs/research_brief.md`](docs/research_brief.md).

## Data sources

All public and free, cached under `data/raw/` so the project reruns offline.

- S&P 500 daily OHLC: a manual WSJ historical export covering 1990 to 2026. High,
  Low and Close are real back to 1990; the export only carries a real Open from
  2008 on. If the file is missing the code falls back to the FRED `SP500` series
  (close only, about ten years).
- VIX and the VIX term structure (`VIX9D`, `VIX3M`, `VIX6M`), plus `VVIX`, `SKEW`,
  the Nasdaq-100 `VXN` and `RVX`: Cboe daily history CSVs.
- 3-month Treasury rate (FRED `DGS3MO`) and a credit spread, kept as context.

A note on sources: the brief mentioned Yahoo Finance (yfinance) as an option, but
Yahoo was rate-limited during the build, so the VIX family comes from Cboe's own
daily files and the S&P 500 comes from a WSJ export with a FRED fallback. The
aligned daily dataset is 9311 rows from 1990-01-03 to 2026-12-22. The VIX reaches
back to 1990, the VIX term structure to 2011, and the Nasdaq-100 VXN to 2009,
which sets the usable window for each test.

## Method in plain language

1. Build a tidy daily dataset aligned on S&P 500 trading days (`src/data.py`),
   9311 rows from 1990-01-03 to 2026-12-22.
2. Target: the next 21 trading days of annualized realized volatility, computed
   from daily log returns (sample standard deviation times the square root of
   252), in the same vol-point units as the VIX. It uses only future returns.
3. Features (`src/features.py`), all known at the close of day t: VIX level and
   changes, term-structure slopes (VIX9D/VIX, VIX3M/VIX, VIX6M/VIX), trailing
   realized vol over 5, 10 and 21 days, trailing returns, and the gap between VIX
   and trailing realized vol. A unit test proves no feature uses data from after
   day t.
4. Five forecasters (`src/models.py`): a naive baseline (forecast equals the
   current VIX), a HAR-style linear regression, a GARCH(1,1) volatility model, and
   gradient-boosted trees in a default and a tuned version. They are scored out of
   sample with a purged and embargoed walk-forward (expanding window), with a
   21-day gap between train and test so the overlapping forward-vol label cannot
   leak. The pooled out-of-sample set is 2788 contiguous rows from 2015-10-15 to
   2026-11-20, each scored once. The same comparison is run at horizons of 5, 10,
   21 and 63 days.
5. VRP significance (`src/stats_tests.py`): the ex-post VRP (VIX minus forward
   realized vol) is tested with Newey-West (HAC) standard errors using 21 lags,
   which handles the overlap in adjacent daily windows, overall and by regime. The
   same test is run on the Nasdaq-100 (VXN minus Nasdaq-100 forward realized vol)
   as a cross-asset check.
6. VRP by regime (`src/vrp.py`): VIX minus realized vol (ex-post) and VIX minus
   the model forecast (ex-ante), averaged overall and split by high/low VIX.
7. Backtest (`src/backtest.py`): a variance-swap-style proxy on non-overlapping
   21-day periods. For each period the payoff is implied variance (VIX squared)
   minus realized variance. Always-short takes every period; the timed variants
   short only when the ex-ante VRP (VIX minus a forecast) beats a threshold set
   only from the training window that precedes the out-of-sample periods. Net of
   transaction costs, with Sharpe, Sortino, Calmar, max drawdown, and the
   Probabilistic and Deflated Sharpe ratios for the best proxy strategy, plus a
   cost and threshold sensitivity grid.

## Main findings (real numbers from the run)

### The VRP is real and significant

The mean ex-post VRP is positive and strongly significant under HAC (Newey-West)
standard errors that account for the overlapping windows.

| Window / asset            | Mean VRP | HAC t-stat | p-value   | N    |
|---------------------------|----------|------------|-----------|------|
| S&P 500, full since 1990  | 4.01     | 14.88      | < 0.0001  | 9258 |
| S&P 500, since 2011       | 3.49     | 7.83       | < 0.0001  | 3988 |
| Nasdaq-100 (VXN) since 2009 | 2.88   | 6.30       | < 0.0001  | 4325 |

It is positive and significant in both high-VIX and low-VIX regimes on both
assets. On the out-of-sample modeling rows the mean ex-post VRP is +3.49 vol
points (+2.67 in the low-VIX regime, +4.32 in the high-VIX regime), so implied
volatility exceeded realized on average, a bit more in higher-volatility periods.

### GARCH forecasts best; gradient boosting does not beat the baselines

Out-of-sample accuracy at the 21-day horizon, pooled over 2788 contiguous test
rows (2015-10-15 to 2026-11-20), each eligible row scored once:

| Model         | OOS R-squared | RMSE  | MAE   |
|---------------|---------------|-------|-------|
| GARCH         | **0.311**     | 8.34  | 5.30  |
| HAR linear    | 0.277         | 8.54  | 5.03  |
| Naive (VIX)   | 0.228         | 8.83  | 6.23  |
| GBT (tuned)   | 0.215         | 8.90  | 5.06  |
| GBT (default) | 0.174         | 9.13  | 5.30  |

GARCH is the best forecaster and comfortably beats the naive VIX rule. Gradient
boosting is the weakest: even the tuned model (0.215) sits slightly below the
naive benchmark (0.228), and the default (0.174) is well below it. On these
features the flexible model does not help.

Skill is horizon-dependent. GARCH is best at every horizon. It is high at short
horizons (R-squared 0.45 at 5 days) and decays toward zero by 63 days, where the
naive VIX rule (-0.12) and gradient boosting (-0.09) turn negative, worse than
predicting the mean. Extending the GARCH estimation history back to 1990 hurts
rather than helps (R-squared 0.24 vs 0.31), because the longer window pushes the
persistence term alpha + beta close to 1 (0.99 vs 0.94), a regime effect.

### Timing does not beat always-short

The variance-swap-style proxy backtest over 133 non-overlapping 21-day periods.
The timed strategies use a threshold set only from the training window that
precedes the out-of-sample periods (mean ex-post training VRP of 3.43).

| Strategy             | Sharpe | Sortino | Calmar | Max drawdown (proxy) |
|----------------------|--------|---------|--------|----------------------|
| Always short         | **0.250** | 0.264 | 0.081  | -20.20               |
| Timed (VIX-GBT signal) | 0.114 | 0.120 | 0.035  | -20.53               |
| Timed (VIX-HAR signal) | 0.066 | 0.070 | 0.021  | -20.20               |
| Buy-and-hold (price only) | 0.712 | 0.996 | 0.332 | -0.38             |

Always shorting earns the premium with the highest Sharpe among the proxy
strategies. Both timing variants trade less and earn less, so on this sample the
forecast-based timing adds no value. No threshold in the sensitivity grid lifts a
timed Sharpe above always-short, and costs from 0 to 20 bps barely change the
result. For the best proxy strategy (always-short) the Probabilistic Sharpe is
0.73 and the Deflated Sharpe is 0.66. Both are well below the 0.95 usually
required, so the always-short proxy Sharpe is not statistically distinguishable
from zero over 133 periods with strong left skew and fat tails. The statistically
significant result is the mean VRP itself (HAC test above), not the proxy
strategy's Sharpe.

The buy-and-hold Sharpe (0.71) is higher, but it is price-only (no dividends),
uses the S&P price series, and is annualized daily, so it is not directly
comparable to the proxy strategies, which annualize at about 12 non-overlapping
periods a year and measure a variance payoff rather than a stock return. The
annualized return and drawdown levels for the proxy are in proxy units, not real
P&L; only Sharpe and the equity-curve shape are scale-free.

## Honest limitations

- The backtest payoff is a variance-swap-style proxy (implied variance minus
  realized variance), not a tradable option P&L. A real short-vol position would
  trade an option strip and face margin, slippage, gaps and liquidity. The
  annualized return and drawdown levels depend on an arbitrary notional; only
  Sharpe and the equity-curve shape are scale-free.
- The VIX is itself a model-based measure of implied volatility, not a traded
  price.
- The forward-vol target uses overlapping 21-day windows, so adjacent daily rows
  are highly correlated. The walk-forward gap and the HAC standard errors handle
  the leakage and inference, but the effective sample is smaller than the row
  count suggests.
- The proxy backtest covers 133 non-overlapping periods with heavy left skew and
  fat tails from a few crashes, so the Sharpe figures are noisy and
  regime-dependent.
- The choice of timing rule and the train/test split point are design decisions,
  so the backtest is in-sample for those choices even though the threshold value
  is set only from training data.

## How to rerun

```
make setup     # create .venv and install pinned requirements
make run        # run everything with the project's .venv
```

`make run` calls `run_all.py` with the project's `.venv` interpreter. It builds
the dataset from the cached raw files, builds the features and target, runs the
five forecasting models (plus the multi-horizon and GARCH-history comparisons),
computes the VRP and its HAC significance for the S&P 500 and the Nasdaq-100, runs
the backtest with the richer metrics, makes the charts, and writes every table to
`outputs/tables/` and every figure to `outputs/figures/`. As its last step it
also builds the interactive dashboard at `docs/index.html`. A fixed seed (42)
makes it reproducible.

To rebuild only the dashboard from the existing tables (no model re-run):

```
.venv/bin/python scripts/build_dashboard.py
```

Other commands: `make data` (build the dataset only), `make test` (unit tests),
`make lint` (ruff), `make clean` (remove generated outputs).

## Layout

```
src/config.py       shared settings (seed, horizon, paths)
src/data.py         download, cache, clean and align the raw data
src/features.py     the forward realized-vol target and the features
src/models.py       the five models, walk-forward, multi-horizon, GARCH sensitivity
src/stats_tests.py  HAC (Newey-West) VRP significance, S&P and Nasdaq-100
src/vrp.py          volatility risk premium by regime
src/backtest.py     the variance-swap-style proxy backtest, metrics and sensitivity
src/plots.py        the matplotlib charts
scripts/build_dataset.py  build and cache the dataset from raw files
scripts/build_dashboard.py  build docs/index.html from the result tables
run_all.py          run everything end to end, then build the dashboard
docs/index.html     interactive Plotly dashboard
docs/research_brief.md  short written research brief
tests/              tests for the target, features, leakage, stats, backtest, Nasdaq
```
