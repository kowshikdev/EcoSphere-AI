import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
from build_hazard_grid import build, robust_minmax


def test_robust_minmax_range_and_clipping():
    s = pd.Series(list(range(100)) + [10_000])  # one outlier
    out = robust_minmax(s)
    assert out.min() == 0 and out.max() == 1


def test_robust_minmax_rejects_constant():
    with pytest.raises(ValueError):
        robust_minmax(pd.Series([3.0] * 10))


def test_build_inverts_spei_and_drops_nan():
    n = 200
    raw = pd.DataFrame({
        "latitude": np.linspace(-50, 50, n), "longitude": np.linspace(-100, 100, n),
        "flood_occurrence_pct": np.linspace(0, 50, n), "lst_day_c": np.linspace(5, 40, n),
        "spei12_mean": np.linspace(1.5, -1.5, n),  # driest cell last
    })
    raw.loc[0, "lst_day_c"] = np.nan
    out = build(raw)
    assert len(out) == n - 1
    assert out["drought"].iloc[-1] == 1.0  # most negative SPEI -> highest drought risk
    assert ((out[["flood", "heat", "drought"]] >= 0) & (out[["flood", "heat", "drought"]] <= 1)).all().all()
