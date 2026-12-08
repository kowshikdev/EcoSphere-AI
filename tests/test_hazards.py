import pandas as pd
import pytest

from hazards import HazardGrid, compute_cri, load_grid


def _grid(**kw):
    df = pd.DataFrame({
        "latitude": [10.0, 10.0], "longitude": [20.0, 21.0],
        "flood": [0.1, 0.9], "heat": [0.2, 0.8], "drought": [0.3, 0.7],
    })
    return HazardGrid(df, **kw)


def test_lookup_returns_nearest_cell():
    h = _grid().lookup(10.1, 20.9)
    assert (h.flood, h.heat, h.drought) == (0.9, 0.8, 0.7)


def test_lookup_beyond_max_distance_is_none():
    assert _grid(max_distance_km=60).lookup(40.0, 100.0) is None


def test_lookup_handles_antimeridian():
    df = pd.DataFrame({"latitude": [0.0], "longitude": [179.75], "flood": [0.5], "heat": [0.5], "drought": [0.5]})
    assert HazardGrid(df).lookup(0.0, -179.75) is not None


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_rejects_out_of_range_values(bad):
    df = pd.DataFrame({"latitude": [0.0], "longitude": [0.0], "flood": [bad], "heat": [0.5], "drought": [0.5]})
    with pytest.raises(ValueError):
        HazardGrid(df)


def test_rejects_missing_columns():
    with pytest.raises(ValueError):
        HazardGrid(pd.DataFrame({"latitude": [0.0], "longitude": [0.0]}))


def test_load_grid_missing_file_is_none(tmp_path):
    assert load_grid(str(tmp_path / "nope.csv")) is None


def test_cri_is_weighted_sum():
    assert compute_cri(1.0, 0.0, 0.5, 0.4, 0.3, 0.3) == pytest.approx(0.55)
