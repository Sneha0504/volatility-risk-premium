# Is the equity volatility risk premium real, forecastable, and tradable?

A short research brief. Work done December 2026. Author: Sneha Mishra.

## Question

Equity index options tend to price in more volatility than the market later
delivers. That gap is the volatility risk premium (VRP). This project asks three
concrete questions and answers each with out-of-sample evidence:

1. Is the VRP statistically real once you account for overlapping windows?
2. Can a model forecast forward realized volatility better than just reading the
   VIX, and do flexible machine-learning models beat simple classical ones?
3. Does timing a short-volatility position on the forecast beat always shorting?

The honest short answer: the premium is real and significant, a classical GARCH
model is the best forecaster (gradient boosting is not), and timing does not beat
always shorting on this sample.

## Data

All sources are public and free, and every download is cached under `data/raw/`
so the project reruns offline.

- S&P 500 daily OHLC: a manual WSJ historical export covering 1990 to 2026. High,
  Low and Close are real back to 1990; the export only carries a real Open from
  2008 on. If the file is missing the code falls back to the FRED `SP500` series
  (close only, about ten years).
- VIX, VIX9D, VIX3M, VIX6M, VVIX, SKEW, VXN, RVX: Cboe daily history CSVs.
- 3-month Treasury rate (`DGS3MO`) and a credit spread: FRED, used as context.

The aligned daily dataset is 9311 rows from 1990-01-03 to 2026-12-22. The VIX is
available from 1990, the VIX term structure (VIX9D) from 2011, and the Nasdaq-100
VXN from 2009, which sets the usable windows for each test below.

## Method

**Target.** The target is the next 21 trading days of annualized realized
volatility, computed from daily log returns (sample standard deviation times the
square root of 252), in the same vol-point units as the VIX. It uses only future
returns.

**Features.** All features are known at the close of day t: VIX level and changes,
term-structure slopes (VIX9D/VIX, VIX3M/VIX, VIX6M/VIX), trailing realized vol
over 5, 10 and 21 days, trailing returns, and the gap between VIX and trailing
realized vol. A unit test checks that no feature uses data from after day t.

**Forecast models.** Five forecasters are compared: a naive baseline (forecast
equals the current VIX), a HAR-style linear regression on trailing realized vol,
a GARCH(1,1) volatility model, and gradient-boosted trees in a default and a
tuned version. They are scored out of sample with a purged and embargoed
walk-forward (expanding window), with a 21-day gap between train and test so the
overlapping forward-vol label cannot leak. The pooled out-of-sample set is 2788
contiguous rows from 2015-10-15 to 2026-11-20, each scored once.

**Inference.** The VRP is tested with Newey-West (HAC) standard errors using 21
lags, which accounts for the overlap in adjacent daily 21-day windows. The same
test is run on the Nasdaq-100 (VXN minus Nasdaq-100 forward realized vol) as a
cross-asset check.

**Backtest.** A variance-swap-style proxy on non-overlapping 21-day periods. For
each period the payoff is implied variance (VIX squared) minus realized variance.
Always-short takes every period; the timed variants short only when the ex-ante
VRP (VIX minus a forecast) beats a threshold set only from the training window
that precedes the out-of-sample periods. Results are net of transaction costs,
with a sensitivity grid over costs and thresholds.

## Results

**The VRP is real.** The mean ex-post VRP is positive and strongly significant.
On the full S&P 500 history the mean is 4.01 vol points (HAC t = 14.88,
p < 0.0001, N = 9258); on the complete-feature window since 2011 it is 3.49 points
(t = 7.83, p < 0.0001). It is significant in both high-VIX and low-VIX regimes.
The Nasdaq-100 confirms it: VXN minus Nasdaq-100 forward realized vol averages
2.88 points (t = 6.30, p < 0.0001), significant in both regimes.

**GARCH forecasts best; gradient boosting does not beat the baselines.**
Out-of-sample R-squared at the 21-day horizon:

| Model        | OOS R-squared | RMSE  |
|--------------|---------------|-------|
| GARCH        | 0.311         | 8.34  |
| HAR          | 0.277         | 8.54  |
| Naive (VIX)  | 0.228         | 8.83  |
| GBT (tuned)  | 0.215         | 8.90  |
| GBT (default)| 0.174         | 9.13  |

GARCH is the best forecaster and comfortably beats the naive VIX rule. Gradient
boosting is the weakest: even the tuned model (0.215) sits slightly below the
naive benchmark (0.228), and the default (0.174) is well below it. The flexible
model does not help here.

**Skill is horizon-dependent.** GARCH is best at every horizon. Skill is high at
short horizons (GARCH R-squared 0.45 at 5 days) and decays toward zero by 63
days, where the naive VIX rule and gradient boosting both turn negative (worse
than predicting the mean). Extending the GARCH estimation history back to 1990
hurts rather than helps (R-squared 0.24 vs 0.31), because the longer window
pushes the persistence term alpha + beta close to 1, a regime effect.

**Timing does not beat always-short.** On the proxy backtest (133 non-overlapping
periods):

| Strategy     | Sharpe | Sortino | Calmar |
|--------------|--------|---------|--------|
| Always short | 0.250  | 0.264   | 0.081  |
| Timed (VIX-GBT) | 0.114 | 0.120 | 0.035 |
| Timed (VIX-HAR) | 0.066 | 0.070 | 0.021 |

Always shorting earns the premium with the highest Sharpe. Both timing variants
trade less and earn less. No threshold in the sensitivity grid lifts a timed
Sharpe above always-short, and costs from 0 to 20 bps barely move the result. For
the best proxy strategy (always-short) the Probabilistic Sharpe is 0.73 and the
Deflated Sharpe is 0.66. Both are well below the 0.95 usually required, so the
always-short proxy Sharpe is not statistically distinguishable from zero over 133
periods with strong left skew and fat tails. The statistically significant result
is the mean VRP itself (the HAC test), not the proxy strategy's Sharpe.

The price-only buy-and-hold S&P baseline has a higher Sharpe (0.71), but it is a
different asset annualized at a different frequency and is not directly comparable
to the variance-payoff proxy.

## Conclusion

The equity volatility risk premium is real and statistically significant on both
the S&P 500 and the Nasdaq-100 after accounting for overlapping windows. Forward
realized volatility is forecastable, and a classical GARCH model beats the naive
VIX benchmark out of sample, while gradient-boosted trees do not beat the simple
baselines. Timing a short-volatility position on the forecast does not improve on
always shorting over this sample. The clean finding is that the premium exists and
is best harvested simply, not that a machine-learning timing overlay adds value.

## Limitations

- The backtest payoff is a variance-swap-style proxy, not a tradable option P&L.
  Levels depend on an arbitrary notional, so only Sharpe and the equity-curve
  shape are scale-free. A real short-vol position would face margin, slippage,
  gaps and liquidity.
- The VIX is itself a model-based measure of implied volatility, not a traded
  price.
- The forward-vol target uses overlapping 21-day windows, so adjacent daily rows
  are highly correlated. The walk-forward gap and HAC standard errors handle the
  leakage and inference, but the effective sample is smaller than the row count.
- The proxy backtest covers 133 non-overlapping periods with heavy left skew and
  fat tails driven by a few crashes, so the Sharpe figures are noisy and
  regime-dependent.
- The choice of timing rule and the train/test split point are design decisions,
  so the backtest is in-sample for those choices even though the threshold value
  is set only from training data.
