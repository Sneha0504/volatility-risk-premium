"""Tests for the GARCH unit-scaling helper and the HAC mean test.

These check the two new pieces that are easy to get wrong: the conversion from a
daily variance (in percent^2) to an annualized vol point, and the Newey-West
mean test on an autocorrelated series.
"""

import numpy as np
import pandas as pd

from src.models import annualized_vol_from_daily_variance
from src.stats_tests import hac_mean_test


def test_annualized_vol_scaling():
    # A constant daily variance of 1.0 percent^2 means a daily vol of 1 percent.
    # Annualized that is sqrt(252) * 1 = about 15.87 vol points.
    daily_var = np.ones(21) * 1.0
    out = annualized_vol_from_daily_variance(daily_var)
    assert np.isclose(out, np.sqrt(252.0))

    # A daily vol of 1.26 percent (variance about 1.5874) annualizes to ~20, a
    # typical VIX level, which confirms the units are vol points like VIX.
    daily_var2 = np.ones(21) * (20.0**2 / 252.0)
    assert np.isclose(annualized_vol_from_daily_variance(daily_var2), 20.0)


def test_hac_mean_test_on_known_mean():
    # A series with a clear positive mean and small noise should test as
    # significantly different from zero.
    rng = np.random.default_rng(0)
    series = pd.Series(5.0 + rng.normal(0, 0.5, size=500))
    out = hac_mean_test(series)
    assert np.isclose(out["mean_vrp"], series.mean())
    assert out["p_value"] < 0.05
    assert out["n"] == 500


def test_hac_widens_se_under_autocorrelation():
    # Build a strongly autocorrelated zero-mean series by taking a rolling sum of
    # white noise (like the overlapping VRP windows). The HAC standard error must
    # be larger than the naive standard error that ignores the autocorrelation.
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.normal(0, 1.0, size=1000))
    overlapped = noise.rolling(21).sum().dropna()
    out = hac_mean_test(overlapped)
    naive_se = overlapped.std(ddof=1) / np.sqrt(len(overlapped))
    assert out["hac_se"] > naive_se
