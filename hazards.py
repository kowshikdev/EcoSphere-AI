"""Hazard lookup: nearest-cell reads from a precomputed global grid.

The grid (data/hazard_grid.csv) is produced by scripts/export_hazard_grid.py
from Google Earth Engine datasets. Each hazard column is a risk score in
[0, 1], higher = riskier. See data/README.md for provenance.

There is deliberately no synthetic fallback: if the grid is missing the API
reports that instead of inventing numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0
HAZARD_COLUMNS = ("flood", "heat", "drought")
DEFAULT_GRID_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "hazard_grid.csv")
# Grid is 0.5 deg (~55 km at the equator); a half-diagonal is ~39 km. Beyond
# this a query point is not inside any cell we have data for (e.g. ocean cells
# are absent from the grid, so coastal queries can still match a land cell).
DEFAULT_MAX_DISTANCE_KM = 60.0


@dataclass(frozen=True)
class Hazards:
    flood: float
    heat: float
    drought: float
    distance_km: float


def _unit_xyz(lat_deg, lon_deg) -> np.ndarray:
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    return np.column_stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


class HazardGrid:
    def __init__(self, df: pd.DataFrame, max_distance_km: float = DEFAULT_MAX_DISTANCE_KM):
        required = {"latitude", "longitude", *HAZARD_COLUMNS}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"hazard grid missing columns: {sorted(missing)}")
        if df.empty:
            raise ValueError("hazard grid is empty")
        for c in HAZARD_COLUMNS:
            if df[c].isna().any() or df[c].min() < 0 or df[c].max() > 1:
                raise ValueError(f"hazard column '{c}' must be in [0, 1] with no NaN")
        self._df = df.reset_index(drop=True)
        self._tree = cKDTree(_unit_xyz(self._df["latitude"], self._df["longitude"]))
        self.max_distance_km = max_distance_km

    @classmethod
    def from_csv(cls, path: str, **kwargs) -> "HazardGrid":
        return cls(pd.read_csv(path), **kwargs)

    def lookup(self, lat: float, lon: float) -> Hazards | None:
        """Nearest grid cell, or None if none lies within max_distance_km."""
        chord, idx = self._tree.query(_unit_xyz([lat], [lon])[0])
        distance_km = 2 * EARTH_RADIUS_KM * np.arcsin(min(chord / 2, 1.0))
        if distance_km > self.max_distance_km:
            return None
        row = self._df.iloc[int(idx)]
        return Hazards(float(row["flood"]), float(row["heat"]), float(row["drought"]), float(distance_km))


def load_grid(path: str | None = None) -> HazardGrid | None:
    """Load the grid, or None if the file does not exist."""
    path = path or os.getenv("HAZARD_GRID_PATH", DEFAULT_GRID_PATH)
    if not os.path.exists(path):
        return None
    return HazardGrid.from_csv(path)


def compute_cri(flood: float, heat: float, drought: float,
                flood_weight: float, heat_weight: float, drought_weight: float) -> float:
    """Weighted Climate Risk Index. Weights are used as given (not renormalised)."""
    return flood_weight * flood + heat_weight * heat + drought_weight * drought
