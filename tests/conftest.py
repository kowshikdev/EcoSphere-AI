"""Test fixture: a SYNTHETIC hazard grid, for tests only.

The real grid (data/hazard_grid.csv) comes from scripts/export_hazard_grid.py.
Tests must not depend on it, so we write a deterministic fake one to a temp
dir and point the app at it *before* app.py is imported.
"""
import os
import tempfile

import numpy as np
import pandas as pd

_lats, _lons = np.meshgrid(np.arange(-89.75, 90, 0.5), np.arange(-179.75, 180, 0.5), indexing="ij")
_df = pd.DataFrame({
    "latitude": _lats.ravel(),
    "longitude": _lons.ravel(),
    "flood": (0.5 + 0.5 * np.sin(np.radians(_lats.ravel()) * 3)).round(4),
    "heat": (0.5 + 0.5 * np.cos(np.radians(_lons.ravel()) * 2)).round(4),
    "drought": (0.5 + 0.5 * np.sin(np.radians(_lats.ravel() + _lons.ravel()))).round(4),
})
_path = os.path.join(tempfile.mkdtemp(prefix="ecosphere_test_"), "hazard_grid.csv")
_df.to_csv(_path, index=False)
os.environ["HAZARD_GRID_PATH"] = _path
