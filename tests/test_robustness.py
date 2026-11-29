"""The raw-index variant keeps the smoothed panel's counties and weights, and still adds up."""
import os

import numpy as np
import pandas as pd

from housing import backtest as bt
from housing import panel
from housing.config import data_dirs
from housing.robustness import build_raw_panel, seasonal_naive


def test_raw_panel_keeps_counties_and_weights_and_adds_up(built):
    raw, smoothed = data_dirs()
    os.environ["HOUSING_ZHVI"] = "raw"
    try:
        out = data_dirs()[1]
        assert out != smoothed and out.name == "processed_raw"
        audit = build_raw_panel(raw, smoothed, out)
        Y, S_df, tags, _ = panel.load_hierarchy()
    finally:
        os.environ.pop("HOUSING_ZHVI")
    assert audit["counties_with_full_raw_history"] == audit["counties_in_smoothed_panel"]
    base = pd.read_parquet(smoothed / "county_month.parquet").drop_duplicates("fips").set_index("fips")["hu"]
    rawc = pd.read_parquet(out / "county_month.parquet").drop_duplicates("fips").set_index("fips")["hu"]
    assert rawc.sort_index().equals(base.sort_index())                     # same counties, same weights
    wide = Y.pivot(index="ds", columns="unique_id", values="y")
    counties = [c for c in wide.columns if c.startswith("CTY:")]
    assert np.allclose(wide["US"], wide[counties].sum(axis=1))             # still adds up
    smooth_us = bt.log_wide(panel.load_hierarchy()[0])["US"].diff().std()
    assert bt.log_wide(Y)["US"].diff().std() > smooth_us                   # the raw index is noisier


def test_seasonal_naive_repeats_last_years_growth():
    idx = pd.date_range("2010-01-31", periods=40, freq="ME")
    season = 0.01 * np.sin(2 * np.pi * idx.month / 12)
    L = pd.DataFrame({"US": np.cumsum(0.002 + season)}, index=idx)
    out = seasonal_naive(L, [idx[20]], (1, 3))
    for h, row in zip((1, 3), out.itertuples()):
        assert np.isclose(row.pred, L["US"].iloc[20 - 12 + h] - L["US"].iloc[20 - 12], atol=1e-6)
    assert np.allclose(out["pred"], out["actual"], atol=1e-6)            # a pure seasonal pattern is predicted exactly


def test_newer_release_extends_the_panel_and_scores_frozen_forecasts(built, tmp_path):
    """A release with one more month: same counties, one extra month, and a 1-month outcome to score."""
    from housing import finaltest as ft

    raw, smoothed = data_dirs()
    wide = pd.read_csv(raw / "zhvi_county.csv", dtype={"StateCodeFIPS": str, "MunicipalCodeFIPS": str})
    last = [c for c in wide.columns if c[:2] in ("19", "20")][-1]
    nxt = (pd.Timestamp(last) + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
    wide[nxt] = wide[last] * 1.01                                         # every county up 1% next month
    (raw / "latest").mkdir(exist_ok=True)
    wide.to_csv(raw / "latest" / "zhvi_county.csv", index=False)
    out = tmp_path / "processed_latest"
    audit = build_raw_panel(raw, smoothed, out, name="latest/zhvi_county.csv", extend=True)
    assert audit["counties_with_full_raw_history"] == audit["counties_in_smoothed_panel"]
    L = bt.log_wide(pd.read_parquet(out / "hierarchy_month.parquet"))
    assert L.index[-1] == pd.Timestamp(nxt)
    frozen = pd.DataFrame({"method": "naive", "h": [1, 3], "unique_id": "US", "pred_pct": 0.0, "origin": last})
    got = ft.score_forward(frozen, L)
    assert list(got["h"]) == [1] and np.isclose(got["actual_pct"].iloc[0], 100 * np.log(1.01), atol=1e-6)
