"""Step 2/2: turn raw Earth Engine values into the [0, 1] risk grid the API reads.

    python scripts/build_hazard_grid.py [--raw data/raw_hazards.csv] [--out data/hazard_grid.csv]

Normalisation (stated here so it is auditable, and so it can be changed in one place):
  flood    = robust_minmax(JRC water occurrence %)
  heat     = robust_minmax(MODIS daytime LST, deg C)
  drought  = robust_minmax(-SPEI12)          # negative SPEI = drier = riskier
robust_minmax clips to the [1st, 99th] percentile over all land cells, then
rescales to [0, 1].
"""
import argparse

import pandas as pd

LO_Q, HI_Q = 0.01, 0.99


def robust_minmax(s: pd.Series, lo_q: float = LO_Q, hi_q: float = HI_Q) -> pd.Series:
    lo, hi = s.quantile(lo_q), s.quantile(hi_q)
    if hi <= lo:
        raise ValueError("degenerate range; cannot normalise")
    return ((s.clip(lo, hi) - lo) / (hi - lo)).round(4)


def build(raw: pd.DataFrame) -> pd.DataFrame:
    need = ["latitude", "longitude", "flood_occurrence_pct", "lst_day_c", "spei12_mean"]
    raw = raw[need].dropna()
    return pd.DataFrame({
        "latitude": raw["latitude"],
        "longitude": raw["longitude"],
        "flood": robust_minmax(raw["flood_occurrence_pct"]),
        "heat": robust_minmax(raw["lst_day_c"]),
        "drought": robust_minmax(-raw["spei12_mean"]),
    }).reset_index(drop=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw_hazards.csv")
    p.add_argument("--out", default="data/hazard_grid.csv")
    a = p.parse_args()
    out = build(pd.read_csv(a.raw))
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} cells to {a.out}")
