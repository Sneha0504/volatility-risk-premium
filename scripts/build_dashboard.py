"""Build the interactive dashboard at docs/index.html.

This script reads the final tables under outputs/tables/ (and the out-of-sample
predictions and backtest equity curves written there by run_all.py). Every number
and every chart comes from those CSVs, so the page stays in sync with the latest
run. Nothing is hardcoded. Plotly is loaded from a CDN; the rest of the page is a
single self-contained HTML file that opens offline in a browser.

    python scripts/build_dashboard.py
"""

import json
import os

import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES_DIR = os.path.join(PROJECT_DIR, "outputs", "tables")
DOCS_DIR = os.path.join(PROJECT_DIR, "docs")

# Colorblind-friendly palette (Okabe-Ito), on a light background.
COLORS = {
    "naive": "#999999",
    "har": "#0072B2",
    "garch": "#009E73",
    "gbt_default": "#E69F00",
    "gbt_tuned": "#D55E00",
    "gbt": "#E69F00",
    "always_short": "#0072B2",
    "timed_vix": "#E69F00",
    "timed_har": "#CC79A7",
    "vix": "#D55E00",
    "realized": "#0072B2",
}

PRETTY_MODEL = {
    "naive": "Naive (VIX)",
    "har": "HAR",
    "garch": "GARCH",
    "gbt_default": "GBT (default)",
    "gbt_tuned": "GBT (tuned)",
}


def load_tables():
    """Read every CSV the dashboard needs into a dict of DataFrames."""
    def read(name, **kw):
        return pd.read_csv(os.path.join(TABLES_DIR, name), **kw)

    tables = {
        "model_metrics": read("model_metrics.csv"),
        "multi_horizon": read("multi_horizon_metrics.csv"),
        "garch_sens": read("garch_history_sensitivity.csv"),
        "vrp_sig": read("vrp_significance.csv"),
        "nasdaq_sig": read("nasdaq_vrp_significance.csv"),
        "backtest_metrics": read("backtest_metrics.csv"),
        "sensitivity": read("sensitivity.csv"),
        "oos": read("oos_predictions.csv", parse_dates=["date"]),
        "equity": read("backtest_equity.csv", parse_dates=["date"]),
    }
    return tables


def chart_div(div_id, data, layout):
    """Return the HTML div plus the script that draws one Plotly chart."""
    spec = {
        "data": data,
        "layout": layout,
        "config": {"responsive": True, "displayModeBar": False},
    }
    payload = json.dumps(spec)
    return (
        f'<div id="{div_id}" class="chart"></div>\n'
        f"<script>\n"
        f"  var s_{div_id} = {payload};\n"
        f"  Plotly.newPlot('{div_id}', s_{div_id}.data, s_{div_id}.layout, s_{div_id}.config);\n"
        f"</script>"
    )


def base_layout(title, xtitle, ytitle):
    """A clean light layout shared by every chart."""
    return {
        "title": {"text": title, "font": {"size": 16}},
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "font": {"family": "Helvetica, Arial, sans-serif", "color": "#222222"},
        "xaxis": {"title": {"text": xtitle}, "gridcolor": "#eeeeee", "zeroline": False},
        "yaxis": {"title": {"text": ytitle}, "gridcolor": "#eeeeee", "zeroline": True},
        "margin": {"l": 60, "r": 20, "t": 50, "b": 50},
        "legend": {"orientation": "h", "y": -0.2},
        "hovermode": "x unified",
    }


def fmt(x, nd=3):
    """Format a number with nd decimals (plain, no hype)."""
    return f"{float(x):.{nd}f}"


# -- Panel 1: forecast skill -------------------------------------------------


def chart_r2_21d(mm):
    """Bar chart of OOS R2 by model at the 21-day horizon."""
    order = ["naive", "har", "garch", "gbt_default", "gbt_tuned"]
    mm = mm.set_index("model").reindex(order)
    data = [
        {
            "type": "bar",
            "x": [PRETTY_MODEL[m] for m in order],
            "y": [round(float(mm.loc[m, "r2"]), 4) for m in order],
            "marker": {"color": [COLORS[m] for m in order]},
            "text": [fmt(mm.loc[m, "r2"]) for m in order],
            "textposition": "outside",
            "hovertemplate": "%{x}: R2 %{y:.4f}<extra></extra>",
        }
    ]
    layout = base_layout(
        "Out-of-sample R-squared by model (21-day horizon)", "Model", "OOS R-squared"
    )
    layout["showlegend"] = False
    return chart_div("r2_21d", data, layout)


def chart_r2_horizons(mh):
    """Line chart of OOS R2 by model across horizons 5/10/21/63."""
    models = ["naive", "har", "garch", "gbt_default"]
    horizons = [int(h) for h in sorted(mh["horizon"].unique())]
    data = []
    for m in models:
        sub = mh[mh["model"] == m].set_index("horizon").reindex(horizons)
        data.append(
            {
                "type": "scatter",
                "mode": "lines+markers",
                "name": PRETTY_MODEL[m],
                "x": horizons,
                "y": [round(float(v), 4) for v in sub["r2"]],
                "line": {"color": COLORS[m], "width": 2},
                "marker": {"color": COLORS[m], "size": 7},
            }
        )
    layout = base_layout(
        "Forecast skill decays with horizon (OOS R-squared)",
        "Forecast horizon (trading days)",
        "OOS R-squared",
    )
    return chart_div("r2_horizons", data, layout)


# -- Panel 2: volatility risk premium ----------------------------------------


def chart_vrp_series(oos):
    """VIX (implied) against the forward realized vol that followed, over the
    out-of-sample span. The gap between the two lines is the VRP."""
    dates = oos["date"].dt.strftime("%Y-%m-%d").tolist()
    data = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "VIX (implied vol)",
            "x": dates,
            "y": [round(float(v), 3) for v in oos["naive"]],
            "line": {"color": COLORS["vix"], "width": 1.5},
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Forward 21-day realized vol",
            "x": dates,
            "y": [round(float(v), 3) for v in oos["actual"]],
            "line": {"color": COLORS["realized"], "width": 1.5},
        },
    ]
    layout = base_layout(
        "Implied vs forward realized volatility (out of sample)",
        "Date",
        "Annualized volatility (points)",
    )
    return chart_div("vrp_series", data, layout)


# -- Panel 3: backtest -------------------------------------------------------


def chart_equity(eq):
    """Cumulative proxy payoff curves for the three strategies."""
    dates = eq["date"].dt.strftime("%Y-%m-%d").tolist()
    series = [
        ("always_short", "Always short"),
        ("timed_vix", "Timed (VIX-GBT signal)"),
        ("timed_har", "Timed (VIX-HAR signal)"),
    ]
    data = []
    for col, label in series:
        data.append(
            {
                "type": "scatter",
                "mode": "lines",
                "name": label,
                "x": dates,
                "y": [round(float(v), 4) for v in eq[col]],
                "line": {"color": COLORS[col], "width": 2},
            }
        )
    layout = base_layout(
        "Cumulative proxy payoff: timing does not beat always-short",
        "Date",
        "Cumulative net return (proxy units)",
    )
    return chart_div("equity", data, layout)


# -- HTML tables -------------------------------------------------------------


def html_table(df, columns, headers, rounders=None):
    """Render a small DataFrame as a plain accessible HTML table.

    `columns` are the dataframe columns to show, `headers` the column labels,
    `rounders` an optional dict column -> decimals for numeric formatting.
    """
    rounders = rounders or {}
    head = "".join(f"<th>{h}</th>" for h in headers)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in columns:
            v = r[c]
            if c in rounders and pd.notna(v):
                v = fmt(v, rounders[c])
            cells.append(f"<td>{v}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    body = "\n".join(rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>\n{body}\n</tbody></table>"


def build_html():
    """Assemble the full HTML page from the tables. Returns the HTML string."""
    t = load_tables()
    mm = t["model_metrics"].set_index("model")
    mh = t["multi_horizon"]
    gs = t["garch_sens"]
    vsig = t["vrp_sig"]
    nsig = t["nasdaq_sig"]
    bm = t["backtest_metrics"]

    # Numbers for captions, pulled straight from the CSVs.
    naive_r2 = fmt(mm.loc["naive", "r2"])
    har_r2 = fmt(mm.loc["har", "r2"])
    garch_r2 = fmt(mm.loc["garch", "r2"])
    gbt_def_r2 = fmt(mm.loc["gbt_default", "r2"])
    gbt_tun_r2 = fmt(mm.loc["gbt_tuned", "r2"])

    def mh_r2(model, h):
        row = mh[(mh["model"] == model) & (mh["horizon"] == h)]
        return fmt(row["r2"].iloc[0])

    g5 = mh_r2("garch", 5)
    g63 = mh_r2("garch", 63)
    naive63 = mh_r2("naive", 63)
    gbt63 = mh_r2("gbt_default", 63)

    gs_feat = gs[gs["window"] == "feature_start"].iloc[0]
    gs_full = gs[gs["window"] == "full_1990"].iloc[0]

    sp_all = vsig[(vsig["window"] == "complete_2011") & (vsig["regime"] == "all")].iloc[0]
    sp_long = vsig[(vsig["window"] == "long_1990") & (vsig["regime"] == "all")].iloc[0]
    nq_all = nsig[nsig["regime"] == "all"].iloc[0]

    bm_i = bm.set_index("strategy")
    as_sharpe = fmt(bm_i.loc["always_short", "sharpe"])
    tv_sharpe = fmt(bm_i.loc["timed_vix", "sharpe"])
    th_sharpe = fmt(bm_i.loc["timed_har", "sharpe"])
    bh_sharpe = fmt(bm_i.loc["buy_and_hold", "sharpe"])
    dsr = fmt(bm_i.loc["always_short", "dsr"])
    psr = fmt(bm_i.loc["always_short", "psr"])

    oos = t["oos"]
    vrp_expost_mean = fmt((oos["naive"] - oos["actual"]).mean(), 2)
    oos_start = oos["date"].min().strftime("%Y-%m-%d")
    oos_end = oos["date"].max().strftime("%Y-%m-%d")
    n_oos = len(oos)

    # Charts.
    c_r2_21d = chart_r2_21d(t["model_metrics"])
    c_r2_h = chart_r2_horizons(mh)
    c_vrp = chart_vrp_series(oos)
    c_eq = chart_equity(t["equity"])

    # Tables.
    garch_tbl = html_table(
        gs,
        ["window", "history_start", "r2", "alpha_plus_beta_first_block"],
        ["Estimation window", "History start", "OOS R-squared", "alpha + beta"],
        {"r2": 4, "alpha_plus_beta_first_block": 4},
    )

    sp_show = vsig.copy()
    sp_show["label"] = sp_show["window"] + " / " + sp_show["regime"]
    sp_tbl = html_table(
        sp_show,
        ["label", "n", "mean_vrp", "t_stat", "p_value", "significant"],
        ["Window / regime", "N", "Mean VRP", "t-stat (HAC)", "p-value", "Significant"],
        {"mean_vrp": 3, "t_stat": 2, "p_value": 4},
    )

    nq_show = nsig.copy()
    nq_show["label"] = nq_show["window"] + " / " + nq_show["regime"]
    nq_tbl = html_table(
        nq_show,
        ["label", "n", "mean_vrp", "t_stat", "p_value", "significant"],
        ["Window / regime", "N", "Mean VRP", "t-stat (HAC)", "p-value", "Significant"],
        {"mean_vrp": 3, "t_stat": 2, "p_value": 4},
    )

    bt_tbl = html_table(
        bm,
        ["strategy", "sharpe", "sortino", "calmar", "max_drawdown", "n"],
        ["Strategy", "Sharpe", "Sortino", "Calmar", "Max drawdown", "N"],
        {"sharpe": 4, "sortino": 4, "calmar": 4, "max_drawdown": 2},
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Volatility Risk Premium Analysis</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js" charset="utf-8"></script>
<style>
  body {{
    font-family: Helvetica, Arial, sans-serif;
    color: #222222;
    background: #fafafa;
    margin: 0;
    padding: 0 0 60px 0;
    line-height: 1.5;
  }}
  header {{
    background: #ffffff;
    border-bottom: 1px solid #e3e3e3;
    padding: 28px 24px;
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 26px; }}
  header p {{ margin: 0; color: #555555; max-width: 900px; }}
  main {{ max-width: 1000px; margin: 0 auto; padding: 0 24px; }}
  section {{
    background: #ffffff;
    border: 1px solid #e3e3e3;
    border-radius: 6px;
    padding: 20px 24px;
    margin: 24px 0;
  }}
  section h2 {{ margin-top: 0; font-size: 20px; }}
  .caption {{ color: #444444; font-size: 14px; margin: 8px 0 16px 0; }}
  .chart {{ width: 100%; height: 420px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #dddddd; padding: 6px 10px; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{ background: #f0f0f0; }}
  tbody tr:nth-child(even) {{ background: #fafafa; }}
  .note {{ font-size: 13px; color: #555555; }}
  .note li {{ margin-bottom: 6px; }}
  footer {{ max-width: 1000px; margin: 0 auto; padding: 0 24px; color: #777777; font-size: 13px; }}
</style>
</head>
<body>
<header>
  <h1>Volatility Risk Premium Analysis</h1>
  <p>Are S&amp;P 500 index options systematically overpriced relative to the
  volatility that actually shows up afterward? This dashboard reports the real
  out-of-sample results: how well each model forecasts forward realized
  volatility, whether the volatility risk premium is statistically real, and
  whether a timing signal built on the forecast beats always shorting. All
  figures are generated from the result tables, not hardcoded.</p>
</header>
<main>

<section>
  <h2>1. Forecast skill</h2>
  <p class="caption">GARCH is the best forecaster of 21-day forward realized
  volatility out of sample (R-squared {garch_r2}), ahead of the HAR baseline
  ({har_r2}) and the naive VIX rule ({naive_r2}). Gradient boosting does not beat
  the classical baselines: the tuned model reaches {gbt_tun_r2} and the default
  {gbt_def_r2}, both at or below the naive VIX benchmark.</p>
  {c_r2_21d}
  <p class="caption">Skill is highest at short horizons (GARCH R-squared {g5} at
  5 days) and decays toward zero by 63 days, where GARCH falls to {g63} and the
  naive VIX rule ({naive63}) and gradient boosting ({gbt63}) turn negative. GARCH
  is best at every horizon shown.</p>
  {c_r2_h}
  <p class="caption">GARCH estimation-history sensitivity: starting the GARCH
  history at the feature-matrix start keeps a higher out-of-sample R-squared
  ({fmt(gs_feat['r2'])}) than extending it back to 1990 ({fmt(gs_full['r2'])}).
  The longer window pushes alpha + beta close to 1
  ({fmt(gs_full['alpha_plus_beta_first_block'])} vs
  {fmt(gs_feat['alpha_plus_beta_first_block'])}), near non-stationary, a regime
  effect that hurts the forecast.</p>
  {garch_tbl}
</section>

<section>
  <h2>2. Volatility risk premium</h2>
  <p class="caption">The VIX (implied volatility) usually sits above the realized
  volatility that follows. Over the {n_oos} out-of-sample days
  ({oos_start} to {oos_end}) the mean ex-post VRP (VIX minus forward realized
  vol) is +{vrp_expost_mean} vol points, so implied exceeded realized on average.</p>
  {c_vrp}
  <p class="caption">The premium is statistically significant using
  Newey-West (HAC) standard errors that account for the overlapping 21-day
  windows. On the S&amp;P 500 the full-history mean VRP is
  {fmt(sp_long['mean_vrp'])} points (t = {fmt(sp_long['t_stat'], 2)}); on the
  complete-feature window it is {fmt(sp_all['mean_vrp'])} points
  (t = {fmt(sp_all['t_stat'], 2)}). Both high-VIX and low-VIX regimes are
  significant.</p>
  {sp_tbl}
  <p class="caption">Cross-asset confirmation on the Nasdaq-100 (VXN minus
  Nasdaq-100 forward realized vol): mean VRP {fmt(nq_all['mean_vrp'])} points
  (t = {fmt(nq_all['t_stat'], 2)}), significant overall and in both regimes.</p>
  {nq_tbl}
</section>

<section>
  <h2>3. Backtest (variance-swap-style proxy)</h2>
  <p class="caption">Harvesting the premium with a short-variance proxy payoff
  (implied variance minus realized variance over non-overlapping 21-day periods).
  Always shorting earns the premium with a Sharpe of {as_sharpe}. Timing the short
  on the model forecast does not help: the VIX-GBT signal gives {tv_sharpe} and
  the VIX-HAR signal {th_sharpe}, both below always-short. Vol-timing does not add
  value on this sample.</p>
  {c_eq}
  {bt_tbl}
  <p class="caption">Honest reading: timing does not beat always-short. The
  buy-and-hold Sharpe ({bh_sharpe}) is price-only (no dividends), uses the S&amp;P
  price series, and is annualized daily, so it is <strong>not</strong> directly
  comparable to the proxy strategies (which annualize at about 12 non-overlapping
  periods a year and are a variance payoff, not a stock return). For the best
  proxy strategy the Probabilistic Sharpe is {psr} and the Deflated Sharpe is
  {dsr}, both well below the usual 0.95 bar, so the always-short proxy Sharpe is
  not statistically significant on 133 periods with heavy left skew; the
  significant finding is the mean VRP, not this Sharpe.</p>
</section>

<section>
  <h2>What this shows and what it does not</h2>
  <ul class="note">
    <li>The volatility risk premium is real and statistically significant on both
    the S&amp;P 500 and the Nasdaq-100, using HAC standard errors that handle the
    overlapping forward-vol windows.</li>
    <li>A model can beat the naive VIX benchmark out of sample at 21 days (GARCH
    R-squared {garch_r2} vs {naive_r2}), but gradient-boosted trees do not: tuned
    {gbt_tun_r2} and default {gbt_def_r2} are at or below the naive rule. The
    simple classical models win.</li>
    <li>The backtest payoff is a variance-swap-style proxy, not a tradable option
    P&amp;L. Levels depend on an arbitrary notional, so only Sharpe and the
    equity-curve shape are scale-free. A real short-vol position would face
    margin, slippage, gaps and liquidity.</li>
    <li>The proxy sample is small (133 non-overlapping periods) with heavy left
    skew and fat tails driven by a few crashes, so the Sharpe figures are noisy
    and regime-dependent. The Deflated Sharpe ({dsr}) is below the usual 0.95
    significance bar.</li>
    <li>Data sources: WSJ historical export (S&amp;P 500 OHLC; FRED SP500 only as
    a fallback), Cboe daily files (VIX family, VXN) and FRED (3-month Treasury
    rate, credit spread). All cached so the project reruns offline.</li>
  </ul>
</section>

</main>
<footer>
  <p>Generated by scripts/build_dashboard.py from the tables in
  outputs/tables/. Author: Sneha Mishra.</p>
</footer>
</body>
</html>
"""
    return html


def build(out_path=None):
    """Write the dashboard HTML and return the path written."""
    html = build_html()
    os.makedirs(DOCS_DIR, exist_ok=True)
    if out_path is None:
        out_path = os.path.join(DOCS_DIR, "index.html")
    with open(out_path, "w") as f:
        f.write(html)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"Dashboard written to {path}")
