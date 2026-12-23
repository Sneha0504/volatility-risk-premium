# Resume claims checked against the real run

Each claim below is tested against the actual results from `python run_all.py`.
Numbers are the real ones, not targets. Work done on 2026-12-23.

## Claim (a)

> "Investigated whether S&P 500 index options are overpriced by forecasting
> 21-day realized volatility with gradient-boosted trees on VIX term structure
> and price-derived features, reaching an out-of-sample R-squared of [actual]
> across [actual] years of daily data."

**Verdict: PARTLY TRUE (setup is real; gradient boosting did NOT beat the naive
VIX benchmark, GARCH did).**

What is true: the project forecasts 21-day forward realized volatility with
gradient-boosted trees on VIX term-structure and price-derived features, scored
out of sample with a purged and embargoed walk-forward across a daily pipeline of
9311 rows spanning 1990 to 2026 (about 37 years), with the feature models trained
on the 2011+ window and scored on 2788 out-of-sample rows from 2015 to 2026.

What is wrong: the gradient-boosted model's out-of-sample R-squared is **0.215**
tuned and **0.174** default. Even the tuned version is slightly below the naive
VIX benchmark (**0.228**) and well below HAR (**0.277**) and GARCH (**0.311**).
The sentence implies gradient boosting was the winning model; it was the weakest.
A model can beat the naive VIX benchmark out of sample, but the models that do
are GARCH (0.311) and HAR (0.277), not gradient boosting.

Honest rewrite: "Forecast 21-day forward realized volatility out of sample on
2788 days (2015 to 2026; 1990 to 2026 daily pipeline) by benchmarking GARCH, HAR,
naive and gradient-boosted models on VIX term-structure and price-derived
features; GARCH was the best forecaster out of sample (R-squared 0.31, vs 0.23 for
the naive VIX rule), while gradient-boosted trees reached only 0.21 (below the
naive rule) and did not beat the simple baselines."

## Claim (b)

> "Backtested a volatility-timing signal comparing model forecasts against
> market-implied volatility, generating a [actual] Sharpe ratio net of
> transaction costs on a reproducible FRED and yfinance pipeline processing
> [actual] trading days."

**Verdict: PARTLY TRUE (source corrected; signal is real but adds no value).**

Corrections and real numbers:
- "yfinance" should be **Cboe, FRED and a WSJ S&P export**. Yahoo was rate-limited
  during the build, so the VIX family and VXN come from Cboe daily files, the S&P
  500 from a WSJ historical export (FRED `SP500` fallback), and the rate from
  FRED. It is a reproducible FRED, Cboe and WSJ pipeline.
- Trading days: the pipeline processes **9311** aligned daily rows (1990 to 2026).
  The backtest scores **133** non-overlapping 21-day out-of-sample periods.
- The timing signal was built and backtested net of costs with a variance-swap
  proxy, with the threshold set only from the training window. Its Sharpe is
  **0.11** (VIX-GBT signal) or **0.07** (VIX-HAR signal). The always-short
  benchmark has a higher Sharpe of **0.25**, so the forecast-based timing does not
  add value: it trades less and earns less. No threshold in the sensitivity grid
  beats always-short, and costs from 0 to 20 bps barely change the result.

Honest rewrite: "Backtested a short-volatility timing signal against an
always-short benchmark on a reproducible FRED, Cboe and WSJ pipeline (9311 daily
rows, 133 out-of-sample periods) with the threshold set only from training data;
the timed strategy earned a 0.11 Sharpe net of costs but did not beat always
shorting (0.25 Sharpe), so the forecast-based timing added no value over this
proxy and small sample."

## Two or three most important real numbers

1. The volatility risk premium is real and statistically significant. Mean ex-post
   VRP of **+4.01 vol points** on the full S&P 500 history (HAC t = **14.88**,
   p < 0.0001) and **+3.49** since 2011 (t = 7.83), positive and significant in
   both high-VIX and low-VIX regimes. The Nasdaq-100 confirms it (**+2.88**,
   t = 6.30). Implied volatility exceeded realized on average.
2. Out-of-sample R-squared at 21 days: GARCH **0.311** > HAR **0.277** > naive VIX
   **0.228** > GBT tuned **0.215** > GBT default **0.174**. The classical GARCH
   model wins; gradient boosting does not beat the simple baselines.
3. Backtest Sharpe net of costs over 133 non-overlapping periods: always-short
   **0.25** vs timed **0.11** (VIX-GBT) and **0.07** (VIX-HAR). Timing does not
   beat always-short. The best proxy strategy has a Deflated Sharpe of **0.66**
   (below the 0.95 significance bar, so the proxy Sharpe is not statistically
   significant). The statistically significant result is the mean VRP itself (the
   HAC test above), not the proxy strategy's Sharpe.

Dates the work was done: 2026-12-23.
