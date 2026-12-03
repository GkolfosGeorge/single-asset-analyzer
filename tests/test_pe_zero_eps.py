"""v0.1.10: EPS exactly 0 gives NaN P/E without a 'divide by zero' warning."""

import warnings

import numpy as np
import pandas as pd

from valuation import pe as P


def test_zero_eps_no_warning_and_same_result():
    days = pd.date_range("2026-01-05", periods=4, freq="D")
    close = pd.Series([100.0, 100.0, 100.0, 100.0], index=days)
    ttm = pd.DataFrame({"period_end": pd.to_datetime(["2025-12-31"] * 1),
                        "available": pd.to_datetime(["2026-01-01"]),
                        "eps_ttm": [0.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")            # any RuntimeWarning fails the test
        res = P.daily_pe(close, ttm)
    assert res["pe"].isna().all() and res["loss"].all()

    ttm2 = ttm.assign(eps_ttm=[4.0])
    res2 = P.daily_pe(close, ttm2)
    assert np.allclose(res2["pe"], 25.0)
