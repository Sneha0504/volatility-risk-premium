"""Volatility risk premium (VRP) analysis.

Two views of the premium, both in annualized vol points:
  - Ex-post VRP = VIX minus the realized vol that actually happened over the
    next 21 days. This tells us, after the fact, whether implied vol was high
    relative to what the market delivered.
  - Model (ex-ante) VRP = VIX minus the model's forecast of forward realized
    vol. This is the tradable signal, known at day t, used by the backtest.

We report the average VRP over the whole out-of-sample period and split by
regime (high vs low VIX, using the median VIX as the cut).
"""

import os

import pandas as pd


def add_vrp_columns(oos):
    """Return a copy of the OOS predictions with VRP columns attached.

    In the OOS table the `naive` column is the VIX level at day t.
    """
    out = oos.copy()
    out["vix"] = out["naive"]
    out["vrp_expost"] = out["vix"] - out["actual"]
    out["vrp_gbt"] = out["vix"] - out["gbt"]
    out["vrp_har"] = out["vix"] - out["har"]
    return out


def regime_summary(oos):
    """Average the VRP columns overall and by high/low VIX regime.

    The regime split uses the median VIX over the sample: days at or above the
    median are 'high VIX', the rest are 'low VIX'.
    """
    data = add_vrp_columns(oos)
    cut = data["vix"].median()
    regime = pd.Series("low_vix", index=data.index)
    regime[data["vix"] >= cut] = "high_vix"

    cols = ["vrp_expost", "vrp_gbt", "vrp_har"]
    rows = {}
    rows["all"] = data[cols].mean()
    rows["low_vix"] = data.loc[regime == "low_vix", cols].mean()
    rows["high_vix"] = data.loc[regime == "high_vix", cols].mean()

    table = pd.DataFrame(rows).T
    table["n_days"] = [
        len(data),
        (regime == "low_vix").sum(),
        (regime == "high_vix").sum(),
    ]
    table.index.name = "regime"
    return table, cut


def run(oos, save=True):
    """Build and optionally save the VRP-by-regime summary table."""
    table, cut = regime_summary(oos)

    if save:
        tables_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "outputs",
            "tables",
        )
        os.makedirs(tables_dir, exist_ok=True)
        table.round(4).to_csv(os.path.join(tables_dir, "vrp_summary.csv"))

    return table, cut
