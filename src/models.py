"""Forecast 21-day forward realized volatility with five scored models.

Models:
  (a) naive       - forecast equals the current VIX level (the `vix` feature).
  (b) HAR         - linear regression on the trailing realized vol features
                    (rv_5, rv_10, rv_21), the classic HAR-RV setup.
  (c) GARCH(1,1)  - a GARCH(1,1) fit with the `arch` package on the daily S&P
                    log returns, turned into a 21-day-ahead annualized vol.
  (d) GBT         - HistGradientBoostingRegressor on all 17 features. We report
                    both a default GBT (gbt_default) and a GBT whose
                    hyperparameters were tuned on training data only (gbt_tuned,
                    purged inner validation, no leakage). That is five scored
                    models in total: naive, har, garch, gbt_default, gbt_tuned.

Everything is scored out of sample with a walk-forward expanding window and a
PURGE + EMBARGO. Because the target looks 21 trading days into the future,
consecutive days overlap, so we leave a gap of HORIZON (21) rows between the end
of each training block and the start of the matching test block. The gap is
taken from the TRAINING side: for a test block that starts at test_start we
train on rows 0..test_start-HORIZON-1, so the last training target (which looks
21 rows ahead) stops just before the test window and cannot overlap it. The test
blocks themselves are contiguous, so every out-of-sample row from INITIAL_TRAIN
to the end is scored exactly once with no skipped rows. All five models are
scored on the SAME pooled out-of-sample rows.
"""

import os

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import HORIZON, SEED, TRADING_DAYS
from src.features import build_features

# Walk-forward settings.
INITIAL_TRAIN = 1200  # first ~30% of the 3988 rows is the first training block
TEST_SIZE = 63  # each test block is about one quarter of trading days
GAP = HORIZON  # skip 21 rows between train and test to avoid overlap leakage

# The HAR baseline only uses the trailing realized vol features.
HAR_FEATURES = ["rv_5", "rv_10", "rv_21"]

# Small GBT tuning grid, searched once on training data only (see tune_gbt).
GBT_GRID = {
    "learning_rate": [0.05, 0.1],
    "max_depth": [None, 3],
    "max_leaf_nodes": [15, 31],
    "l2_regularization": [0.0, 1.0],
}


def walk_forward_blocks(n, initial_train=INITIAL_TRAIN, gap=GAP, test_size=TEST_SIZE):
    """Yield (train_end, test_start, test_end) index positions.

    The first test block starts at initial_train. For each test block we train on
    rows 0..test_start-gap-1 (the gap purges/embargoes the overlapping training
    targets out of the test window), test on test_start..test_end, then move
    test_start straight to the next row. Test blocks are therefore contiguous and
    together cover every row from initial_train to the end exactly once.
    """
    test_start = initial_train
    while test_start <= n - 1:
        train_end = test_start - gap - 1
        test_end = min(test_start + test_size - 1, n - 1)
        yield train_end, test_start, test_end
        # Contiguous: the next test block starts right after this one.
        test_start = test_end + 1


def annualized_vol_from_daily_variance(daily_variances):
    """Turn an array of daily variance forecasts (in percent^2) into one
    annualized vol in percent (the same units as VIX).

    A 21-day-ahead annualized vol is sqrt(252 * mean(daily variance over the 21
    days)). Because the returns fed to the GARCH model are in percent units
    (100 * log return), the variance is already in percent^2, so the result is a
    vol point comparable to VIX.
    """
    return np.sqrt(TRADING_DAYS * np.mean(daily_variances))


def garch_block_forecast(returns_hist, block_dates, horizon=HORIZON):
    """GARCH(1,1) h-day-ahead vol forecasts for one test block.

    `returns_hist` is the daily return series in percent units (100*log_ret),
    indexed by date, over whatever estimation history the CALLER chose (see
    run_walk_forward, which bounds it to start at the feature-matrix start so
    GARCH uses the same training window as the other models). `block_dates` are
    the dates of the test block. We fit the GARCH parameters ONCE on returns
    strictly before the block (dates < block_dates[0]), freeze them, re-filter
    the conditional variance forward through every trading day up to the end of
    the block, forecast `horizon` days ahead at each day, then pick out exactly
    the block dates.

    Using every trading day in `returns_hist` (not a copy reindexed to the
    complete-case feature index) keeps the ~7 days inside the modeling window
    where a non-GARCH feature (skew or vvix) is missing: the feature matrix drops
    those rows, but the daily return still belongs in the GARCH history. That gap
    detail barely moves the numbers; what matters for comparability is the start
    of the window, which the caller sets. The parameters never see the block, and
    the forecast at day t only uses returns up to day t, exactly like the other
    features, so this stays leak-safe.

    Returns a numpy array of annualized vol forecasts, one per block date.
    """
    first, last = block_dates[0], block_dates[-1]

    # Fit the parameters on returns strictly before the block.
    train = returns_hist[returns_hist.index < first]
    res_fit = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")

    # Freeze those parameters and re-filter over every trading day up to the end
    # of the block, then forecast `horizon` days ahead from each day. `start` is
    # the position of the first block date inside this filtered series.
    full = returns_hist[returns_hist.index <= last]
    res_fixed = arch_model(full, mean="Constant", vol="GARCH", p=1, q=1).fix(res_fit.params)
    start_pos = full.index.get_loc(first)
    fc = res_fixed.forecast(horizon=horizon, start=start_pos, reindex=False)

    # fc.variance is indexed by date over the trading days from `first` to `last`.
    # Average the daily variances across the horizon, annualize, then line the
    # result up on exactly the block dates (dropping any in-between days that the
    # feature matrix excluded).
    daily_var = fc.variance
    ann_vol = np.sqrt(TRADING_DAYS * daily_var.mean(axis=1))
    return ann_vol.reindex(block_dates).to_numpy()


def tune_gbt(X_train, y_train):
    """Pick GBT hyperparameters using ONLY training data.

    We hold out the last part of the training window as an inner validation set,
    with a HORIZON-row embargo between the inner-train and inner-validation rows
    so no overlapping target leaks across the split. We score a small grid on the
    validation RMSE and return the best config. The pooled out-of-sample test set
    is never touched here.

    This is called ONCE, on the first training window, and the chosen params are
    reused for every later block. That keeps the walk-forward fast and avoids any
    chance of the tuning peeking at later data.
    """
    n = len(X_train)
    val_size = max(int(0.2 * n), TEST_SIZE)
    val_start = n - val_size
    inner_train_end = val_start - HORIZON  # embargo HORIZON rows before validation

    Xi_tr, yi_tr = X_train.iloc[:inner_train_end], y_train.iloc[:inner_train_end]
    Xi_val, yi_val = X_train.iloc[val_start:], y_train.iloc[val_start:]

    best_params = None
    best_rmse = np.inf
    for lr in GBT_GRID["learning_rate"]:
        for depth in GBT_GRID["max_depth"]:
            for leaves in GBT_GRID["max_leaf_nodes"]:
                for l2 in GBT_GRID["l2_regularization"]:
                    params = {
                        "learning_rate": lr,
                        "max_depth": depth,
                        "max_leaf_nodes": leaves,
                        "l2_regularization": l2,
                    }
                    model = HistGradientBoostingRegressor(random_state=SEED, **params)
                    model.fit(Xi_tr, yi_tr)
                    pred = model.predict(Xi_val)
                    rmse = np.sqrt(mean_squared_error(yi_val, pred))
                    if rmse < best_rmse:
                        best_rmse = rmse
                        best_params = params
    return best_params, best_rmse


def run_walk_forward(X, y, returns_full):
    """Run the purged + embargoed walk-forward evaluation for all models.

    `returns_full` is the daily S&P return in percent units (100*log_ret) for
    every trading day, indexed by date. We bound the GARCH estimation history to
    START at the feature-matrix start (X.index[0]) so GARCH uses the SAME
    training window as naive, HAR and the GBT (all of which only see 2011+ rows);
    a model horse-race must hold the window fixed, so GARCH gets no silent extra
    history. Within that window every trading day is kept, including the ~7 days
    the feature matrix drops for a missing skew/vvix value.

    Returns (oos, tuned_params) where oos is a DataFrame indexed by date over the
    pooled out-of-sample rows with columns: actual, naive, har, garch,
    gbt_default, gbt_tuned (all annualized vol points). A `gbt` alias column
    equal to gbt_default is kept so the rest of the pipeline still works.
    """
    # Same training window as the other models: GARCH history starts at X's first
    # date, keeping the gap days inside that span.
    returns_hist = returns_full[returns_full.index >= X.index[0]]

    # Tune the GBT once, on the first training window only (no leakage).
    first_train_end, _, _ = next(iter(walk_forward_blocks(len(X))))
    tuned_params, _ = tune_gbt(
        X.iloc[: first_train_end + 1], y.iloc[: first_train_end + 1]
    )

    records = []
    for train_end, test_start, test_end in walk_forward_blocks(len(X)):
        train_slice = slice(0, train_end + 1)
        test_slice = slice(test_start, test_end + 1)

        X_train, y_train = X.iloc[train_slice], y.iloc[train_slice]
        X_test, y_test = X.iloc[test_slice], y.iloc[test_slice]

        # (a) Naive: forecast is just the current VIX level.
        naive_pred = X_test["vix"].to_numpy()

        # (b) HAR linear baseline on trailing realized vol only.
        har = LinearRegression()
        har.fit(X_train[HAR_FEATURES], y_train)
        har_pred = har.predict(X_test[HAR_FEATURES])

        # (c) GARCH(1,1) on daily returns, refit once per block.
        garch_pred = garch_block_forecast(returns_hist, X.index[test_slice])

        # (d1) Default gradient-boosted trees on all features.
        gbt_def = HistGradientBoostingRegressor(random_state=SEED)
        gbt_def.fit(X_train, y_train)
        gbt_def_pred = gbt_def.predict(X_test)

        # (d2) Tuned gradient-boosted trees (params from training data only).
        gbt_tun = HistGradientBoostingRegressor(random_state=SEED, **tuned_params)
        gbt_tun.fit(X_train, y_train)
        gbt_tun_pred = gbt_tun.predict(X_test)

        block = pd.DataFrame(
            {
                "actual": y_test.to_numpy(),
                "naive": naive_pred,
                "har": har_pred,
                "garch": garch_pred,
                "gbt_default": gbt_def_pred,
                "gbt_tuned": gbt_tun_pred,
            },
            index=X_test.index,
        )
        records.append(block)

    oos = pd.concat(records)
    # Backward-compatible alias used by vrp/backtest/plots.
    oos["gbt"] = oos["gbt_default"]
    return oos, tuned_params


def score(actual, pred):
    """Return R2, RMSE and MAE for one model's pooled OOS predictions."""
    return {
        "r2": r2_score(actual, pred),
        "rmse": np.sqrt(mean_squared_error(actual, pred)),
        "mae": mean_absolute_error(actual, pred),
    }


MODEL_NAMES = ["naive", "har", "garch", "gbt_default", "gbt_tuned"]


def model_metrics(oos):
    """Build the metrics table from the pooled OOS predictions DataFrame."""
    rows = []
    for name in MODEL_NAMES:
        stats = score(oos["actual"], oos[name])
        stats["model"] = name
        rows.append(stats)
    table = pd.DataFrame(rows)[["model", "r2", "rmse", "mae"]]
    return table.set_index("model")


def garch_sanity(oos):
    """Report how many GARCH forecasts land outside a sensible 8..80 range."""
    g = oos["garch"]
    inside = ((g >= 8) & (g <= 80)).sum()
    return {
        "min": float(g.min()),
        "max": float(g.max()),
        "n_inside_8_80": int(inside),
        "n_total": len(g),
    }


# Horizons compared in the multi-horizon study (trading days). 21 is the primary
# horizon used everywhere else in the project.
MULTI_HORIZONS = [5, 10, 21, 63]

# Models scored at every horizon. gbt_tuned is intentionally left out here: the
# tuned GBT is only reported at the 21-day horizon (in model_metrics.csv) to keep
# the multi-horizon runtime reasonable. naive is kept as the VIX level at every
# horizon for comparability, even though VIX is a 30-day implied-vol measure.
MULTI_MODELS = ["naive", "har", "garch", "gbt_default"]


def run_horizon_models(X, y, returns_full, horizon):
    """Purged + embargoed walk-forward for ONE horizon, four models.

    Same walk-forward as run_walk_forward, but the purge/embargo gap equals this
    horizon (so the last training target cannot overlap the test window) and we
    skip the GBT tuning. GARCH uses the same training window as the other models:
    its history is bounded to start at this horizon's feature-matrix start
    (gap days inside that span kept). Returns the pooled out-of-sample DataFrame
    with columns actual, naive, har, garch, gbt_default. All four models are
    scored on the SAME pooled rows.
    """
    # Same training window as the other models (see run_walk_forward).
    returns_hist = returns_full[returns_full.index >= X.index[0]]

    records = []
    for train_end, test_start, test_end in walk_forward_blocks(len(X), gap=horizon):
        train_slice = slice(0, train_end + 1)
        test_slice = slice(test_start, test_end + 1)

        X_train, y_train = X.iloc[train_slice], y.iloc[train_slice]
        X_test, y_test = X.iloc[test_slice], y.iloc[test_slice]

        # (a) Naive: forecast is just the current VIX level.
        naive_pred = X_test["vix"].to_numpy()

        # (b) HAR linear baseline on trailing realized vol only.
        har = LinearRegression()
        har.fit(X_train[HAR_FEATURES], y_train)
        har_pred = har.predict(X_test[HAR_FEATURES])

        # (c) GARCH(1,1), h-step ahead, refit once per block.
        garch_pred = garch_block_forecast(returns_hist, X.index[test_slice], horizon=horizon)

        # (d) Default gradient-boosted trees on all features.
        gbt_def = HistGradientBoostingRegressor(random_state=SEED)
        gbt_def.fit(X_train, y_train)
        gbt_def_pred = gbt_def.predict(X_test)

        block = pd.DataFrame(
            {
                "actual": y_test.to_numpy(),
                "naive": naive_pred,
                "har": har_pred,
                "garch": garch_pred,
                "gbt_default": gbt_def_pred,
            },
            index=X_test.index,
        )
        records.append(block)

    return pd.concat(records)


def run_multi_horizon(save=True):
    """Score the forecasting models at horizons 5, 10, 21 and 63 trading days.

    For each horizon we rebuild the h-day forward realized vol target, run the
    SAME purged + embargoed walk-forward (gap = that horizon) for naive, HAR,
    GARCH h-step and the default GBT, then collect R2, RMSE, MAE and the pooled
    out-of-sample row count. Returns the long metrics table.
    """
    from src.data import build_dataset

    df = build_dataset(save=False)
    returns_full = (df["log_ret"] * 100.0).dropna()

    rows = []
    for horizon in MULTI_HORIZONS:
        X, y = build_features(df, horizon=horizon)
        oos = run_horizon_models(X, y, returns_full, horizon)
        for name in MULTI_MODELS:
            stats = score(oos["actual"], oos[name])
            rows.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "r2": stats["r2"],
                    "rmse": stats["rmse"],
                    "mae": stats["mae"],
                    "n_oos": len(oos),
                }
            )

    table = pd.DataFrame(rows)[["horizon", "model", "r2", "rmse", "mae", "n_oos"]]

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(
            os.path.join(tables_dir, "multi_horizon_metrics.csv"), index=False
        )

    return table


def garch_only_walk_forward(X, y, returns_hist, horizon=HORIZON, gap=GAP):
    """GARCH-only pooled OOS forecasts plus the first block's alpha+beta.

    Runs the same purged + embargoed blocks as the full walk-forward but scores
    only GARCH, using whatever `returns_hist` estimation window is passed in.
    Returns (pred_array, actual_array, first_block_persistence), where
    persistence is the GARCH(1,1) alpha[1] + beta[1] fitted on the history
    strictly before the first block, a quick read on how the window shapes the
    model (closer to 1.0 means a more persistent, near-unit-root fit).
    """
    preds = []
    actuals = []
    persistence = None
    for _, test_start, test_end in walk_forward_blocks(len(X), gap=gap):
        block_dates = X.index[test_start : test_end + 1]
        preds.append(garch_block_forecast(returns_hist, block_dates, horizon=horizon))
        actuals.append(y.iloc[test_start : test_end + 1].to_numpy())
        if persistence is None:
            train = returns_hist[returns_hist.index < block_dates[0]]
            res = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off")
            persistence = float(res.params["alpha[1]"] + res.params["beta[1]"])
    return np.concatenate(preds), np.concatenate(actuals), persistence


def run_garch_history_sensitivity(save=True):
    """Show how GARCH's 21-day R2 depends on its estimation-history START.

    The main pipeline starts the GARCH history at the feature-matrix start
    (2011) so every model shares the same training window. This sensitivity
    re-runs the SAME 21-day blocks with two histories: feature_start (the
    default) and full_1990 (the whole return series back to 1990). Extending the
    history to 1990 LOWERS GARCH's out-of-sample R2 and pushes the fitted
    persistence (alpha+beta) toward a unit root, an honest sign that the extra
    pre-2011 data does not help here (most likely a regime / structural-break
    effect). Writes a small table with the window, its start date, pooled OOS
    rows, R2, RMSE and the first-block alpha+beta.
    """
    from src.data import build_dataset

    df = build_dataset(save=False)
    X, y = build_features(df)
    returns_full = (df["log_ret"] * 100.0).dropna()

    windows = {
        "feature_start": returns_full[returns_full.index >= X.index[0]],
        "full_1990": returns_full,
    }

    rows = []
    for label, returns_hist in windows.items():
        pred, actual, persistence = garch_only_walk_forward(X, y, returns_hist)
        rows.append(
            {
                "window": label,
                "history_start": str(returns_hist.index[0].date()),
                "n_oos": len(actual),
                "r2": r2_score(actual, pred),
                "rmse": np.sqrt(mean_squared_error(actual, pred)),
                "alpha_plus_beta_first_block": persistence,
            }
        )
    table = pd.DataFrame(rows)[
        ["window", "history_start", "n_oos", "r2", "rmse", "alpha_plus_beta_first_block"]
    ]

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(
            os.path.join(tables_dir, "garch_history_sensitivity.csv"), index=False
        )

    return table


def run(save=True):
    """Run the whole model stage: returns (metrics_table, oos, tuned_params)."""
    from src.data import build_dataset

    df = build_dataset(save=False)
    X, y = build_features(df)

    # Daily returns in percent units for the GARCH model, over every trading day.
    # run_walk_forward bounds the GARCH history to start at the feature-matrix
    # start (X.index[0]) so GARCH trains on the same 2011+ window as the other
    # models; within that window it keeps the ~7 days the feature matrix drops for
    # a missing skew/vvix value. See run_garch_history_sensitivity for what
    # happens if the window is instead extended back to 1990.
    returns_full = (df["log_ret"] * 100.0).dropna()

    oos, tuned_params = run_walk_forward(X, y, returns_full)
    metrics = model_metrics(oos)

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        metrics.round(4).to_csv(os.path.join(tables_dir, "model_metrics.csv"))

    return metrics, oos, tuned_params


if __name__ == "__main__":
    metrics, oos, tuned_params = run()
    print("Out-of-sample test rows:", len(oos))
    print(f"Test period: {oos.index.min().date()} to {oos.index.max().date()}")
    print()
    print("Model comparison (out of sample):")
    print(metrics.round(4).to_string())
    print()
    print("Tuned GBT params:", tuned_params)
    print()
    sanity = garch_sanity(oos)
    print(
        f"GARCH forecasts: min={sanity['min']:.1f}, max={sanity['max']:.1f}, "
        f"{sanity['n_inside_8_80']}/{sanity['n_total']} inside the 8-80 range."
    )
    print()
    best = metrics["rmse"].idxmin()
    print(f"The '{best}' model has the lowest RMSE.")
    if best in ("gbt_default", "gbt_tuned"):
        print("A gradient-boosted model wins on RMSE.")
    else:
        print("GBT does NOT beat the naive/HAR/GARCH baselines on RMSE.")
