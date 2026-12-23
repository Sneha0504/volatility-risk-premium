"""Run the whole project end to end and print the key numbers.

Steps: build the dataset from the cached raw files, build the features and
target, run the five forecasting models with walk-forward evaluation (plus the
multi-horizon comparison), compute the volatility risk premium and its HAC
significance (S&P and Nasdaq-100), run the backtest, make the charts, and build
the dashboard at docs/index.html. Every output table and figure is written under
outputs/.

    python run_all.py
"""

import os

import pandas as pd

from src import backtest, models, plots, stats_tests, vrp
from src.config import HORIZON
from src.data import build_dataset
from src.features import build_features
from src.models import INITIAL_TRAIN

TABLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "tables")


def save_dashboard_inputs(oos, threshold):
    """Persist the out-of-sample predictions and the three proxy strategies'
    cumulative payoff curves.

    These two CSVs let scripts/build_dashboard.py draw the VRP time series and the
    backtest equity curves by reading plain tables, so the dashboard never has to
    re-run the walk-forward models. Nothing here changes the verified metric
    tables; it only writes two extra files the dashboard reads.
    """
    os.makedirs(TABLES_DIR, exist_ok=True)
    oos.to_csv(os.path.join(TABLES_DIR, "oos_predictions.csv"), index_label="date")

    periods = backtest.build_periods(oos)
    short_net = backtest.always_short_returns(periods)
    vix_net = backtest.timed_returns_signal(periods, periods["vrp_signal"], threshold)[0]
    har_net = backtest.timed_returns_signal(
        periods, periods["vrp_signal_har"], threshold
    )[0]
    equity_all = pd.DataFrame(
        {
            "always_short": short_net.cumsum(),
            "timed_vix": vix_net.cumsum(),
            "timed_har": har_net.cumsum(),
        },
        index=periods.index,
    )
    equity_all.to_csv(os.path.join(TABLES_DIR, "backtest_equity.csv"), index_label="date")


def main():
    print("=" * 70)
    print("Volatility Risk Premium Analysis")
    print("=" * 70)

    # 1. Data and features.
    df = build_dataset(save=True)
    X, y = build_features(df)
    print(f"Dataset rows: {len(df)} ({df.index.min().date()} to {df.index.max().date()})")
    print(f"Usable modeling rows: {len(X)} with {X.shape[1]} features")

    # 2. Models (purged + embargoed walk-forward, out of sample).
    metrics, oos, tuned_params = models.run(save=True)
    print()
    print(f"Model comparison (pooled out of sample, {len(oos)} test rows):")
    print(metrics.round(4).to_string())
    print(f"Tuned GBT params: {tuned_params}")
    sanity = models.garch_sanity(oos)
    print(
        f"GARCH forecasts: min={sanity['min']:.1f}, max={sanity['max']:.1f}, "
        f"{sanity['n_inside_8_80']}/{sanity['n_total']} inside 8-80."
    )
    best = metrics["rmse"].idxmin()
    if best in ("gbt_default", "gbt_tuned"):
        print(f"Best model by RMSE is '{best}'. A gradient-boosted model wins.")
    else:
        print(f"Best model by RMSE is '{best}'. GBT does NOT beat the baselines.")

    # 2a. Multi-horizon forecasting comparison (5, 10, 21, 63 trading days).
    multi = models.run_multi_horizon(save=True)
    print()
    print("Multi-horizon forecast comparison (R2 by model and horizon):")
    print(multi.round(4).to_string(index=False))

    # 2a2. GARCH estimation-history sensitivity (feature-matrix start vs 1990).
    garch_sens = models.run_garch_history_sensitivity(save=True)
    print()
    print("GARCH 21-day R2 by estimation-history start:")
    print(garch_sens.round(4).to_string(index=False))

    # 2b. VRP statistical significance (HAC / Newey-West) on both windows.
    stats_tests.run(df, save=True)

    # 2c. Nasdaq-100 cross-asset VRP significance (VXN minus Nasdaq realized vol).
    stats_tests.run_nasdaq(df, save=True)

    # 3. Volatility risk premium.
    vrp_table, cut = vrp.run(oos, save=True)
    vrp_data = vrp.add_vrp_columns(oos)
    print()
    print(f"Volatility risk premium by regime (VIX median cut = {cut:.2f}):")
    print(vrp_table.round(3).to_string())
    mean_expost = vrp_data["vrp_expost"].mean()
    if mean_expost > 0:
        print(f"Mean ex-post VRP = {mean_expost:.2f} > 0: implied vol exceeded realized on average.")
    else:
        print(f"Mean ex-post VRP = {mean_expost:.2f} <= 0: implied vol did NOT exceed realized on average.")

    # 4. Backtest. The timing threshold is the mean ex-post VRP (VIX minus the
    # realized vol that followed) over the training window that precedes the
    # out-of-sample periods, so no scored period is used to pick it. We stop the
    # window HORIZON rows before the first out-of-sample row, because the forward
    # realized-vol label of those last rows is built from returns that fall inside
    # the first scored period. This is the same gap the walk-forward uses.
    train_vrp = X["vix"].iloc[: INITIAL_TRAIN - HORIZON] - y.iloc[: INITIAL_TRAIN - HORIZON]
    results, sensitivity, equity, threshold = backtest.run(oos, train_vrp, save=True)
    print()
    print(f"Backtest (proxy, net of costs, timing threshold = {threshold:.2f}):")
    print(results.round(4).to_string())
    print()
    print("Sensitivity to cost and threshold (timed strategy):")
    print(sensitivity.round(4).to_string(index=False))

    # 4b. Richer backtest metrics: Sortino, Calmar, max drawdown, a HAR-timed
    # variant, a price-only buy-and-hold baseline, and PSR/DSR for the best proxy
    # strategy. The buy-and-hold series uses the S&P close over the OOS span.
    metrics_table, best_strat = backtest.run_metrics(
        oos, train_vrp, df["sp500_close"], save=True
    )
    print()
    print("Backtest metrics (Sharpe, Sortino, Calmar, drawdown; PSR/DSR on best):")
    print(metrics_table.round(4).to_string(index=False))
    print(f"Best proxy strategy by Sharpe: {best_strat}")

    # 4c. Persist the OOS predictions and the three-strategy cumulative payoff
    # curves so the dashboard can be built from plain CSVs (no model re-run).
    save_dashboard_inputs(oos, threshold)

    # 5. Charts.
    plots.make_all(oos, vrp_data, equity, metrics)
    print()
    print("Charts written to outputs/figures/, tables to outputs/tables/.")

    # 6. Interactive dashboard (reads the CSVs just written, writes docs/index.html).
    from scripts.build_dashboard import build

    out_path = build()
    print(f"Dashboard written to {out_path}")


if __name__ == "__main__":
    main()
