"""Make the charts. Plain matplotlib defaults, nothing fancy.

Every chart uses real computed data passed in from the pipeline. Figures are
saved as PNGs under outputs/figures/.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

FIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "outputs",
    "figures",
)


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=120, bbox_inches="tight")
    plt.close(fig)


def forecast_vs_actual(oos):
    """GBT out-of-sample forecast against the realized vol that followed."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(oos.index, oos["actual"], label="Actual forward realized vol")
    ax.plot(oos.index, oos["gbt"], label="GBT forecast")
    ax.set_title("Forecast vs actual 21-day forward realized volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized volatility (points)")
    ax.grid(True)
    ax.legend()
    _save(fig, "forecast_vs_actual.png")


def vrp_over_time(vrp_data):
    """Ex-post and model VRP over time with a zero reference line."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(vrp_data.index, vrp_data["vrp_expost"], label="Ex-post VRP (VIX - realized)")
    ax.plot(vrp_data.index, vrp_data["vrp_gbt"], label="Model VRP (VIX - GBT forecast)")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Volatility risk premium over time")
    ax.set_xlabel("Date")
    ax.set_ylabel("VRP (volatility points)")
    ax.grid(True)
    ax.legend()
    _save(fig, "vrp_over_time.png")


def equity_curves(equity):
    """Cumulative net return of the timed strategy vs always short."""
    fig, ax = plt.subplots(figsize=(10, 5))
    # Prepend a zero point one day before the first period so both curves start
    # at 0 rather than at the first period's return.
    start = equity.index[0] - pd.Timedelta(days=1)
    zero = pd.DataFrame({"always_short": 0.0, "timed": 0.0}, index=[start])
    curve = pd.concat([zero, equity])
    ax.plot(curve.index, curve["always_short"], label="Always short")
    ax.plot(curve.index, curve["timed"], label="Timed (model signal)")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Cumulative net return: timed vs always short (proxy units)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative net return (proxy)")
    ax.grid(True)
    ax.legend()
    _save(fig, "equity_curves.png")


def model_comparison(metrics):
    """Bar chart of out-of-sample RMSE by model."""
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(metrics.index, metrics["rmse"])
    ax.set_title("Out-of-sample RMSE by model (lower is better)")
    ax.set_xlabel("Model")
    ax.set_ylabel("RMSE (volatility points)")
    ax.grid(True, axis="y")
    _save(fig, "model_comparison.png")


def make_all(oos, vrp_data, equity, metrics):
    """Build every chart in one call."""
    forecast_vs_actual(oos)
    vrp_over_time(vrp_data)
    equity_curves(equity)
    model_comparison(metrics)
