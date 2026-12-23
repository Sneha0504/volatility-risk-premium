"""Tests for the Nasdaq-100 cross-asset VRP significance.

These check that the Nasdaq VRP frame is built the same future-only way as the
S&P target and that the significance table comes out in the same shape as the
S&P table, with finite statistics on real data.
"""

import numpy as np

from src.config import HORIZON, TRADING_DAYS
from src.data import build_dataset
from src.stats_tests import build_nasdaq_table, nasdaq_vrp_frame

EXPECTED_COLUMNS = [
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


def test_nasdaq_vrp_is_future_realized_vol():
    # The VRP is VXN minus the realized vol of the Nasdaq over the next HORIZON
    # days. Check one row against a hand computation of that realized vol.
    df = build_dataset(save=False)
    frame = nasdaq_vrp_frame(df)
    nd_log_ret = np.log(df["nasdaq100"] / df["nasdaq100"].shift(1))

    t = frame.index[100]
    pos = df.index.get_loc(t)
    future = nd_log_ret.iloc[pos + 1 : pos + 1 + HORIZON]
    expected_rv = future.std(ddof=1) * np.sqrt(TRADING_DAYS) * 100.0
    expected_vrp = df.loc[t, "vxn"] - expected_rv
    assert np.isclose(frame.loc[t, "vrp_expost"], expected_vrp)


def test_nasdaq_table_shape_and_finite_stats():
    df = build_dataset(save=False)
    table = build_nasdaq_table(df)

    assert list(table.columns) == EXPECTED_COLUMNS
    assert list(table["regime"]) == ["all", "high_vix", "low_vix"]
    # VXN starts in 2009, so the single window is labelled from that year.
    assert table["window"].iloc[0].startswith("nasdaq_")
    for _, row in table.iterrows():
        assert row["n"] > 0
        assert np.isfinite(row["t_stat"])
        assert 0.0 <= row["p_value"] <= 1.0
