# Volatility Risk Premium Analysis

Repo: `volatility-risk-premium`

GOAL: Test whether S&P 500 index options are systematically overpriced relative to
realized volatility, by forecasting forward realized volatility with a machine
learning model, then testing a volatility-timing signal built on that forecast.

## DATA (public, free)
- S&P 500 daily prices: yfinance, ticker ^GSPC, about 10+ years of daily history.
- VIX index (30-day implied volatility): FRED series VIXCLS, or yfinance ^VIX.
- VIX term structure: yfinance ^VIX9D (9-day) and ^VIX3M (3-month), plus ^VIX6M if available.
- Risk-free rate for context: FRED DGS3MO.
- If the network is blocked, tell exactly which CSV files to download and where to
  place them, then continue with those.
- Cache all raw downloads to data/raw/ so the project reruns offline.

## BUILD
1. Data pipeline (src/data.py): download, clean, align on trading days, handle
   missing values, save a tidy dataset. Document each cleaning decision.
2. Target: next 21 trading days of annualized realized volatility, from daily log
   returns (sample std * sqrt(252)). Target must use only FUTURE returns.
3. Features (src/features.py), all computed using information available at the close
   of day t only: VIX level and changes, term structure slopes (VIX9D/VIX,
   VIX3M/VIX), trailing realized vol over 5, 10, 21 days, trailing returns, and the
   gap between VIX and trailing realized vol. Add a test proving no feature uses data
   from after day t.
4. Models (src/models.py): (a) naive baseline: forecast = current VIX; (b) HAR-style
   linear baseline using trailing realized vol; (c) gradient-boosted trees
   (HistGradientBoostingRegressor or XGBoost). Walk-forward (expanding window)
   evaluation with a gap of >= 21 days between train and test to avoid overlap
   leakage. Report out-of-sample R-squared, RMSE, MAE for every model. Be honest if
   the gradient-boosted model does not beat the baselines.
5. Volatility risk premium: VRP = VIX (implied) minus the model's forecast of
   realized vol. Show average VRP over time and by regime (high/low VIX). Answer
   plainly whether implied vol exceeded realized vol on average.
6. Timing signal and backtest (src/backtest.py): variance-swap-style proxy. For each
   non-overlapping 21-day period, short-variance payoff = implied variance (VIX^2)
   minus realized variance. Compare (a) always short vol vs (b) short only when model
   forecast VRP is above a threshold chosen using ONLY training data, else flat.
   Include transaction costs as a stated assumption (a few bps per trade on notional),
   report net of costs: annualized return, annualized vol, Sharpe, max drawdown,
   number of trades. Sensitivity check on cost and threshold.
7. Charts in conventional Excel/Python style (matplotlib defaults, axes, gridlines,
   labels, standard palettes). No stylized or "AI-looking" charts. Include: forecast
   vs actual realized vol, VRP over time, strategy equity curves vs always-short,
   model comparison.
8. Reproducibility: pinned requirements.txt, a single command to rerun everything
   (Makefile or run_all.py), a fixed random seed, unit tests for target, features,
   and the leakage check.
9. README: the question, data sources, method in plain language, main findings with a
   few key numbers, honest limitations (proxy payoff is not tradable option P&L, VIX
   is model-based, overlapping windows, regime dependence, backtest is in-sample for
   design choices), and how to rerun.

## RULES
- Report only what the runs produce. If results are weaker than expected, say so in
  the README.
- Plain language, no hype, no em dashes.

## RESUME_CLAIMS.md
After the build, test each bullet against the real results and mark TRUE, PARTLY TRUE
(say what to change), or FALSE. Replace the numbers with the actual ones:
- (a) "Investigated whether S&P 500 index options are overpriced by forecasting
  21-day realized volatility with gradient-boosted trees on VIX term structure and
  price-derived features, reaching an out-of-sample R-squared of [actual] across
  [actual] years of daily data."
- (b) "Backtested a volatility-timing signal comparing model forecasts against
  market-implied volatility, generating a [actual] Sharpe ratio net of transaction
  costs on a reproducible FRED and yfinance pipeline processing [actual] trading days."
Also list the two or three most important real numbers and the dates the work was done.

## CODE STYLE (standing rule)
Write simple, readable code as if a student wrote it. Straightforward and well
structured, not complex or over-engineered. It must actually work. It should not look
AI-generated. No AI/Claude attribution anywhere (commits, PRs, code, docs); author as
the user only.
