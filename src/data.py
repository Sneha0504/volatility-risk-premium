"""Download, cache, clean and align the raw market data.

Data sources (all public and free):
  - S&P 500 daily OHLC: a local Wall Street Journal export saved under
    data/raw/ (sp500_full.csv, also kept as HistoricalPrices.csv). This is a
    manual download covering 1990-2026. High, Low and Close are real back to
    1990, but the WSJ export only carries a real Open from 2008 on; before 2008
    it just repeats the Close, so we mark those early Opens missing (NaN). If
    the file is missing we fall back to the old FRED series SP500 (close only,
    about the last 10 years) so the pipeline still runs.
  - VIX, VIX9D, VIX3M, VIX6M: Cboe daily price history CSVs (close).
  - VVIX, SKEW: Cboe daily history CSVs (a single value per day).
  - VXN, RVX: Cboe daily OHLC CSVs (close).
  - NASDAQ100 (Nasdaq-100 price, pairs with VXN for later cross-asset work),
    T10Y2Y (10y-2y term spread), BAMLH0A0HYM2 (high yield credit spread) and
    DGS3MO (3 month Treasury rate): FRED. The rate and spread series are context
    only, never features or the target.

Every downloaded file is cached under data/raw/. On later runs we load the
cached copy instead of downloading again, so the project reruns offline. Pass
refresh=True to force a fresh download. The S&P 500 file is never downloaded
here (it is a manual WSJ export); it is always read from the local cache.
"""

import os

import numpy as np
import pandas as pd
import requests

from src.config import PROCESSED_DIR, RAW_DIR

# FRED and Cboe download links.
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"

# Local S&P 500 file names to try, in order. These are manual WSJ exports.
SP500_LOCAL_FILES = ["sp500_full.csv", "HistoricalPrices.csv"]


def _download(url, path):
    """Download a URL to a local file (20 second timeout, follow redirects)."""
    response = requests.get(url, timeout=20, allow_redirects=True)
    response.raise_for_status()
    with open(path, "wb") as f:
        f.write(response.content)


def _cached_path(filename):
    os.makedirs(RAW_DIR, exist_ok=True)
    return os.path.join(RAW_DIR, filename)


def fetch_fred(series, refresh=False, start=None):
    """Return a FRED series as a DataFrame indexed by date with one column.

    FRED marks missing values with "." which we turn into NaN. The default CSV
    range for some series is short, so pass start="1990-01-01" to ask FRED for
    the full history via the cosd parameter.
    """
    path = _cached_path(series + ".csv")
    if refresh or not os.path.exists(path):
        url = FRED_URL.format(series=series)
        if start is not None:
            url = url + "&cosd=" + start
        _download(url, path)

    df = pd.read_csv(path)
    # FRED columns are "observation_date" plus the series name.
    df.columns = ["date", series.lower()]
    df["date"] = pd.to_datetime(df["date"])
    # "." means no observation that day, so treat it as missing.
    df[series.lower()] = pd.to_numeric(df[series.lower()], errors="coerce")
    return df.set_index("date")


def fetch_cboe(name, refresh=False):
    """Return a Cboe OHLC index (VIX, VIX9D, VXN, ...) close as one column.

    The raw file has DATE in MM/DD/YYYY plus OPEN/HIGH/LOW/CLOSE. We keep CLOSE.
    """
    path = _cached_path(name + ".csv")
    if refresh or not os.path.exists(path):
        _download(CBOE_URL.format(name=name), path)

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    out = df[["date", "CLOSE"]].copy()
    out.columns = ["date", name.lower()]
    out[name.lower()] = pd.to_numeric(out[name.lower()], errors="coerce")
    return out.set_index("date")


def fetch_cboe_value(name, refresh=False):
    """Return a single-value Cboe series (VVIX, SKEW) as a one column DataFrame.

    These files have just DATE and one value column (DATE,VVIX or DATE,SKEW),
    not full OHLC, so we read that single column.
    """
    path = _cached_path(name + ".csv")
    if refresh or not os.path.exists(path):
        _download(CBOE_URL.format(name=name), path)

    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    value_col = name  # the second column is named like the series (VVIX, SKEW)
    out = df[["date", value_col]].copy()
    out.columns = ["date", name.lower()]
    out[name.lower()] = pd.to_numeric(out[name.lower()], errors="coerce")
    if name == "VVIX":
        # Cboe's early (2006) VVIX file has a few implausibly low prints, e.g.
        # 15.71 on 2006-03-15. Real VVIX has never been below about 55, so these
        # are clearly bad values; drop anything under 50. This only touches a
        # handful of pre-2007 rows, outside the 2011+ modeling frame, but keeps
        # any long-history VVIX use honest.
        out.loc[out["vvix"] < 50, "vvix"] = np.nan
    return out.set_index("date")


def fetch_sp500(refresh=False):
    """Return S&P 500 daily OHLC, preferring the local WSJ export.

    We look for the manual WSJ files in data/raw/ (sp500_full.csv, then
    HistoricalPrices.csv). The WSJ format has a header "Date, Open, High, Low,
    Close" with leading spaces in the names, dates as MM/DD/YY (newest first).
    High, Low and Close are real back to 1990, but the WSJ export only carries a
    real Open from 2008 on; before 2008 the Open column just repeats the Close,
    so we set those early Opens to NaN (see below). We strip the column names,
    parse the two digit year (90-99 -> 1990s, 00-26 -> 2000s, which is Python's
    default pivot), and sort oldest first.

    If neither local file exists we fall back to the old FRED series SP500,
    which is close only and about the last 10 years. In that case open/high/low
    are left as NaN, so the OHLC based features (Parkinson, Garman-Klass) cannot
    be computed and stay NaN. `refresh` only affects the FRED fallback; the
    local WSJ file is never re-downloaded.
    """
    for filename in SP500_LOCAL_FILES:
        path = os.path.join(RAW_DIR, filename)
        if os.path.exists(path):
            df = pd.read_csv(path)
            # Strip the leading spaces WSJ puts in the column names.
            df.columns = [c.strip() for c in df.columns]
            df["date"] = pd.to_datetime(df["Date"], format="%m/%d/%y")
            out = df[["date", "Open", "High", "Low", "Close"]].copy()
            out.columns = ["date", "sp500_open", "sp500_high", "sp500_low", "sp500_close"]
            for col in ["sp500_open", "sp500_high", "sp500_low", "sp500_close"]:
                out[col] = pd.to_numeric(out[col], errors="coerce")
            # The WSJ export carries no real Open before 2008: it just repeats
            # the Close, so Open == Close on every pre-2008 day. Mark those
            # placeholder Opens missing so the Garman-Klass estimator (which
            # needs a real Open) is NaN there instead of silently wrong. The
            # date < 2008 condition leaves alone the handful of later days where
            # a real Open happens to equal the Close.
            placeholder = (out["sp500_open"] == out["sp500_close"]) & (
                out["date"] < pd.Timestamp("2008-01-01")
            )
            out.loc[placeholder, "sp500_open"] = np.nan
            # WSJ lists newest first; sort oldest first so returns line up.
            return out.set_index("date").sort_index()

    # Fallback: FRED SP500 close only (no OHLC).
    print("WARNING: no local S&P 500 WSJ file found, falling back to FRED SP500 (close only).")
    sp = fetch_fred("SP500", refresh=refresh).rename(columns={"sp500": "sp500_close"})
    sp["sp500_open"] = np.nan
    sp["sp500_high"] = np.nan
    sp["sp500_low"] = np.nan
    return sp[["sp500_open", "sp500_high", "sp500_low", "sp500_close"]]


def _print_starts(df):
    """Print the first date each column actually has a value (NaNs end)."""
    print("Real start date of each column (first non-missing value):")
    for col in df.columns:
        first_valid = df[col].first_valid_index()
        if first_valid is None:
            print(f"  {col:14s}: (all missing)")
        else:
            print(f"  {col:14s}: {first_valid.date()}")


def build_dataset(refresh=False, save=True):
    """Load every series, align them on S&P 500 trading days and clean up.

    Returns a tidy DataFrame indexed by date with these columns:
      sp500_open, sp500_high, sp500_low, sp500_close, log_ret, vix, vix9d,
      vix3m, vix6m, vvix, skew, vxn, rvx, nasdaq100, dgs3mo, term_spread,
      credit_spread

    Series that do not reach back to 1990 are left as NaN before their real
    start (for example vix9d before 2011, vvix before 2006, vxn/rvx before
    2009, credit_spread only the last few years, see note below). We do NOT
    trim the long history to the shortest series; the NaNs are kept on purpose
    so the feature code can pick the modeling window it needs.
    """
    # S&P 500 OHLC from the local WSJ export (or FRED fallback).
    sp500 = fetch_sp500(refresh=refresh)

    # Cboe volatility family.
    vix = fetch_cboe("VIX", refresh=refresh)
    vix9d = fetch_cboe("VIX9D", refresh=refresh)
    vix3m = fetch_cboe("VIX3M", refresh=refresh)
    vix6m = fetch_cboe("VIX6M", refresh=refresh)
    vvix = fetch_cboe_value("VVIX", refresh=refresh)
    skew = fetch_cboe_value("SKEW", refresh=refresh)
    vxn = fetch_cboe("VXN", refresh=refresh)
    rvx = fetch_cboe("RVX", refresh=refresh)

    # FRED price and macro context. The three new FRED series need cosd so FRED
    # returns the full history instead of a short default window.
    nasdaq100 = fetch_fred("NASDAQ100", refresh=refresh, start="1990-01-01")
    term_spread = fetch_fred("T10Y2Y", refresh=refresh, start="1990-01-01").rename(
        columns={"t10y2y": "term_spread"}
    )
    credit_spread = fetch_fred("BAMLH0A0HYM2", refresh=refresh, start="1990-01-01").rename(
        columns={"bamlh0a0hym2": "credit_spread"}
    )
    dgs3mo = fetch_fred("DGS3MO", refresh=refresh)

    # Cleaning decision 1: the S&P 500 calendar defines our trading days. Drop
    # any S&P rows with no close first so the calendar is clean.
    sp500 = sp500.dropna(subset=["sp500_close"])

    # Cleaning decision 2: align everything onto the S&P calendar with a left
    # join. This keeps exactly the S&P trading days and lines up each series by
    # date. Cboe or FRED prints on days the S&P did not trade are dropped.
    df = sp500.join(
        [vix, vix9d, vix3m, vix6m, vvix, skew, vxn, rvx, nasdaq100, term_spread, credit_spread, dgs3mo],
        how="left",
    )

    # Cleaning decision 3: do NOT forward fill any feature or feature source.
    # The VIX family, VVIX, SKEW, VXN, RVX and the S&P OHLC are all used (or
    # could be used) as features, so we leave them exactly as reported and never
    # carry a stale value forward into a feature. Series that start later than
    # 1990 simply stay NaN before their first real print:
    #   vix6m from 2008, vix3m/vxn/rvx from 2009, vix9d from 2011,
    #   vvix from 2006, skew and vix from 1990.

    # Cleaning decision 4: the context rate and macro spreads are never features
    # or the target, so we forward fill them to carry the last known value over
    # settlement gaps. FRED caps the ICE BofA high yield series (credit_spread)
    # to roughly the last three years no matter what cosd we pass, so it only
    # has recent history; forward fill cannot invent values before its first
    # print, so earlier rows stay NaN. The term spread goes back to 1990.
    for col in ["dgs3mo", "term_spread", "credit_spread"]:
        df[col] = df[col].ffill()

    # Cleaning decision 5: daily log return of the S&P close, r_t = ln(P_t/P_t-1).
    df["log_ret"] = np.log(df["sp500_close"] / df["sp500_close"].shift(1))

    # Cleaning decision 6: a row only has to have a price and a return to be
    # kept. We drop rows missing sp500_close or log_ret (just the very first
    # day, which has no prior close). Everything else keeps its NaNs so the long
    # 1990-2026 history survives for the VIX only modeling window.
    before = len(df)
    df = df.dropna(subset=["sp500_close", "log_ret"])
    dropped = before - len(df)
    print(f"Dropped {dropped} row(s) missing a price or return (expected 1: the first day).")

    # Keep columns in a tidy, predictable order.
    df = df[
        [
            "sp500_open",
            "sp500_high",
            "sp500_low",
            "sp500_close",
            "log_ret",
            "vix",
            "vix9d",
            "vix3m",
            "vix6m",
            "vvix",
            "skew",
            "vxn",
            "rvx",
            "nasdaq100",
            "dgs3mo",
            "term_spread",
            "credit_spread",
        ]
    ]
    df.index.name = "date"

    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        df.to_csv(os.path.join(PROCESSED_DIR, "dataset.csv"))

    return df


if __name__ == "__main__":
    data = build_dataset()
    print("Dataset shape:", data.shape)
    print("Date range:", data.index.min().date(), "to", data.index.max().date())
    print()
    _print_starts(data)
    print()
    print(data.tail())
