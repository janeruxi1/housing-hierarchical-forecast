"""Score the forecasts frozen in September 2026 against Zillow's newest release.

    python scripts/download_data.py --latest   # Zillow's newest county file -> data/raw/latest/ (Windows; needs internet)
    python scripts/score_forward.py            # rebuild the same counties from it and score

The recorded backtests are untouched: the newest release is built into data/processed_latest/ (not
committed), keeping the panel's 1,371 counties and weights. Growth is measured within the new
release at both ends, so Zillow's revisions to the forecast month's own value do not count as errors;
the size of that revision is reported separately. Writes reports/metrics/05_forward_scores.csv,
overwritten each month as more horizons come due.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from housing import backtest as bt  # noqa: E402
from housing import finaltest as ft  # noqa: E402
from housing.config import METRICS, PROCESSED, RAW  # noqa: E402
from housing.robustness import build_raw_panel  # noqa: E402

FROZEN = METRICS / "05_forward_forecasts_2026-09.csv"
LATEST = "latest/zhvi_county.csv"
OUT = PROCESSED.parent / "processed_latest"


def main() -> int:
    if not (RAW / LATEST).exists():
        print(f"{RAW / LATEST} is missing: run python scripts/download_data.py --latest first.")
        return 1
    frozen = pd.read_csv(FROZEN)
    origin = pd.Timestamp(frozen["origin"].iloc[0])
    # Only months from the forecast date on are needed, so a county with a hole in 2008 still counts.
    audit = build_raw_panel(RAW, PROCESSED, OUT, name=LATEST, extend=True, start=f"{origin:%Y-%m-%d}")
    print(json.dumps(audit, indent=2))
    if audit["counties_with_full_raw_history"] < audit["counties_in_smoothed_panel"]:
        print("WARNING: some counties lack months since the forecast date; the aggregates cover fewer homes.")
    L_new = bt.log_wide(pd.read_parquet(OUT / "hierarchy_month.parquet"))
    L_old = bt.log_wide(pd.read_parquet(PROCESSED / "hierarchy_month.parquet"))
    ids = frozen["unique_id"].unique()
    revision = 100 * (L_new.loc[origin, ids] - L_old.loc[origin, ids])
    scored = ft.score_forward(frozen, L_new)
    release = L_new.index[-1]
    print(f"Release through {release:%B %Y}; forecasts from {origin:%B %Y}; "
          f"horizons due: {sorted(scored['h'].unique().tolist()) or 'none yet'}")
    print(f"Revision to the {origin:%B %Y} value itself: median {revision.abs().median():.2f} pp, "
          f"largest {revision.abs().max():.2f} pp (not counted as error)")
    if scored.empty:
        return 0
    scored["err"] = scored["pred_pct"] - scored["actual_pct"]
    scored["level"] = ft.level_of_id(scored["unique_id"])
    g = scored.groupby(["h", "level", "method"])
    summary = pd.DataFrame({"series": g.size(), "rmse_pp": np.sqrt(g["err"].apply(lambda e: (e ** 2).mean())),
                            "bias_pp": g["err"].mean()}).reset_index()
    summary.insert(0, "release", f"{release:%Y-%m}")
    summary["origin_revision_median_pp"] = round(float(revision.abs().median()), 4)
    summary.to_csv(METRICS / "05_forward_scores.csv", index=False, float_format="%.6g")
    us = scored[scored["unique_id"] == "US"].pivot_table(index="method", columns="h", values=["pred_pct", "actual_pct"])
    print("\nUS, forecast vs outcome (%):\n", us.round(2).to_string())
    print("\nRMSE (pp), metros:\n", summary[summary["level"] == "Metro"].pivot_table(
        index="method", columns="h", values="rmse_pp").round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
