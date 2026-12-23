"""Statistical significance of the volatility risk premium (VRP).

The ex-post VRP is VIX minus the realized vol that actually followed over the
next 21 trading days. It is measured on OVERLAPPING 21-day windows: two days one
apart share 20 of their 21 forward returns. That overlap makes the VRP series
strongly autocorrelated, so a plain t-test on the mean treats correlated
observations as independent and badly overstates the significance.

We test H0: mean VRP = 0 using Newey-West / HAC standard errors, which correct
for exactly this autocorrelation. Concretely we regress the VRP series on a
constant with statsmodels OLS and cov_type='HAC', maxlags=21 (the overlap
length). The constant's coefficient is the mean VRP; its HAC standard error,
t-stat and p-value are the robust significance test.

We run this on two windows and on high/low VIX regimes within each:
  - the long 1990+ window (from build_vix_only_frame), and
  - the 2011+ complete-case window (from build_features).

The regime split cuts each window at its own median VIX. On a regime subset the
rows are no longer contiguous, so HAC on the subset is an approximation, but it
still down-weights the heavy overlap and is far more honest than a plain t-test.
"""

import os

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import HORIZON
from src.features import build_features, build_vix_only_frame, forward_realized_vol

# A two-sided p-value below this counts as statistically significant.
ALPHA = 0.05


def hac_mean_test(series, maxlags=HORIZON):
    """Test H0: mean of `series` = 0 with Newey-West (HAC) standard errors.

    Regresses the series on a constant only, so the single coefficient is the
    sample mean and its HAC standard error accounts for the overlap-induced
    autocorrelation. Returns a dict with the mean, HAC se, t-stat, p-value and n.
    """
    y = np.asarray(series.dropna(), dtype=float)
    const = np.ones((len(y), 1))
    model = sm.OLS(y, const)
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "n": len(y),
        "mean_vrp": float(res.params[0]),
        "hac_se": float(res.bse[0]),
        "t_stat": float(res.tvalues[0]),
        "p_value": float(res.pvalues[0]),
    }


def expost_vrp(X, y):
    """Ex-post VRP = VIX at day t minus the realized vol over the next 21 days."""
    vrp = X["vix"] - y
    vrp.name = "vrp_expost"
    return vrp


def window_rows(X, y, window_label):
    """Build the HAC rows (overall and by regime) for one modeling window."""
    vrp = expost_vrp(X, y)
    cut = X["vix"].median()
    high = X["vix"] >= cut

    rows = []
    for regime, mask in [
        ("all", pd.Series(True, index=X.index)),
        ("high_vix", high),
        ("low_vix", ~high),
    ]:
        stats = hac_mean_test(vrp[mask])
        stats["window"] = window_label
        stats["regime"] = regime
        stats["vix_median_cut"] = round(float(cut), 2)
        stats["significant"] = bool(stats["p_value"] < ALPHA)
        rows.append(stats)
    return rows


def build_table(df):
    """Return the full VRP significance table over both windows and regimes."""
    X_long, y_long = build_vix_only_frame(df)
    X_cc, y_cc = build_features(df)

    rows = window_rows(X_long, y_long, "long_1990") + window_rows(
        X_cc, y_cc, "complete_2011"
    )
    cols = [
        "window",
        "regime",
        "n",
        "mean_vrp",
        "hac_se",
        "t_stat",
        "p_value",
        "significant",
        "vix_median_cut",
    ]
    return pd.DataFrame(rows)[cols]


def nasdaq_vrp_frame(df):
    """Build the ex-post Nasdaq-100 VRP series.

    VXN is the Cboe implied-vol index for the Nasdaq-100, the Nasdaq twin of VIX.
    The ex-post Nasdaq VRP is VXN at day t minus the realized vol of the
    Nasdaq-100 over the next 21 trading days, built from Nasdaq-100 daily log
    returns exactly like the S&P target. VXN only starts in 2009, so this is a
    single window, not the two the S&P test has. Returns a DataFrame with vxn and
    vrp_expost, dropping rows where either is missing.
    """
    nd_log_ret = np.log(df["nasdaq100"] / df["nasdaq100"].shift(1))
    fwd_rv = forward_realized_vol(nd_log_ret, HORIZON)
    vrp = df["vxn"] - fwd_rv
    frame = pd.DataFrame({"vxn": df["vxn"], "vrp_expost": vrp})
    return frame.dropna()


def nasdaq_rows(frame, window_label):
    """HAC rows (overall and by VXN regime) for the Nasdaq-100 VRP.

    Mirrors window_rows, but splits regimes on the median VXN. The vix_median_cut
    column is kept (for the same shape as the S&P table) and holds the VXN
    median here.
    """
    cut = frame["vxn"].median()
    high = frame["vxn"] >= cut

    rows = []
    for regime, mask in [
        ("all", pd.Series(True, index=frame.index)),
        ("high_vix", high),
        ("low_vix", ~high),
    ]:
        stats = hac_mean_test(frame.loc[mask, "vrp_expost"])
        stats["window"] = window_label
        stats["regime"] = regime
        stats["vix_median_cut"] = round(float(cut), 2)
        stats["significant"] = bool(stats["p_value"] < ALPHA)
        rows.append(stats)
    return rows


def build_nasdaq_table(df):
    """Return the Nasdaq-100 VRP significance table (same shape as the S&P one)."""
    frame = nasdaq_vrp_frame(df)
    window_label = f"nasdaq_{frame.index.min().year}"
    rows = nasdaq_rows(frame, window_label)
    cols = [
        "window",
        "regime",
        "n",
        "mean_vrp",
        "hac_se",
        "t_stat",
        "p_value",
        "significant",
        "vix_median_cut",
    ]
    return pd.DataFrame(rows)[cols]


def run_nasdaq(df, save=True):
    """Build, save and print the Nasdaq-100 VRP significance table."""
    table = build_nasdaq_table(df)

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(
            os.path.join(tables_dir, "nasdaq_vrp_significance.csv"), index=False
        )

    print("\nNasdaq-100 VRP significance (Newey-West / HAC, maxlags = overlap = 21):")
    print(table.round(4).to_string(index=False))
    for _, r in table.iterrows():
        direction = "positive" if r["mean_vrp"] > 0 else "negative"
        verdict = "significant" if r["significant"] else "NOT significant"
        print(
            f"  {r['regime']:9s}: mean VRP {r['mean_vrp']:+.2f} ({direction}), "
            f"HAC t = {r['t_stat']:.2f}, p = {r['p_value']:.4f} -> {verdict}"
        )
    return table


def _verdict(table):
    """Print a plain-language significance verdict per window and regime."""
    for window in ["long_1990", "complete_2011"]:
        sub = table[table["window"] == window]
        print(f"\nWindow {window}:")
        for _, r in sub.iterrows():
            direction = "positive" if r["mean_vrp"] > 0 else "negative"
            if r["significant"]:
                verdict = "statistically significant"
            else:
                verdict = "NOT statistically significant"
            print(
                f"  {r['regime']:9s}: mean VRP {r['mean_vrp']:+.2f} ({direction}), "
                f"HAC t = {r['t_stat']:.2f}, p = {r['p_value']:.4f} -> {verdict}"
            )


def run(df, save=True):
    """Build the VRP significance table, save it and print the verdict."""
    table = build_table(df)

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(
            os.path.join(tables_dir, "vrp_significance.csv"), index=False
        )

    print("\nVRP significance (Newey-West / HAC, maxlags = overlap = 21):")
    print(table.round(4).to_string(index=False))
    _verdict(table)
    return table


if __name__ == "__main__":
    from src.data import build_dataset

    run(build_dataset(save=False))
