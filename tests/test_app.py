"""Smoke tests. Run from the repo root: pytest

Only asserts the shape and edges that were actual bugs (boot crash, no
validation, mutation race, missing key handling) -- not model accuracy,
which no training code here can verify anyway.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient

import app as app_module

client = TestClient(app_module.app)


def test_app_boots():
    assert app_module.app is not None


def test_predict_land_location_returns_explanation():
    r = client.post("/predict", json={"latitude": 19.07, "longitude": 72.87})
    assert r.status_code == 200
    body = r.json()
    assert body["ocean"] is False
    assert body["explanation"] is not None
    assert set(body["explanation"]["contributions"]) == {"latitude", "longitude", "occurrence"}


def test_predict_ocean_location_short_circuits():
    r = client.post("/predict", json={"latitude": 0.0, "longitude": -30.0})
    assert r.status_code == 200
    body = r.json()
    assert body["ocean"] is True
    assert body["explanation"] is None
    assert body["nearest_safe_locations"] == []


@pytest.mark.parametrize("payload", [
    {"latitude": 999, "longitude": 0},
    {"latitude": 0, "longitude": -999},
    {"latitude": 0, "longitude": 0, "flood_weight": 2.0},
])
def test_predict_rejects_out_of_range_input(payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


def test_predict_does_not_mutate_shared_safe_data():
    before_cols = list(app_module.safe_data.columns)
    client.post("/predict", json={"latitude": 51.5, "longitude": -0.1})
    assert list(app_module.safe_data.columns) == before_cols


def test_chat_without_key_degrades_not_crashes():
    r = client.post("/chat", json={"message": "hello"})
    assert r.status_code == 200
    assert "reply" in r.json()


def test_chat_rejects_empty_message():
    r = client.post("/chat", json={"message": ""})
    assert r.status_code == 422


def test_predict_returns_grid_values_not_formula():
    # Risks must come from the hazard grid lookup.
    h = app_module.hazard_grid.lookup(19.07, 72.87)
    body = client.post("/predict", json={"latitude": 19.07, "longitude": 72.87}).json()
    assert body["flood_risk"] == round(h.flood, 2)
    assert body["heat_risk"] == round(h.heat, 2)
    assert body["drought_risk"] == round(h.drought, 2)


def test_predict_503_when_grid_missing(monkeypatch):
    monkeypatch.setattr(app_module, "hazard_grid", None)
    r = client.post("/predict", json={"latitude": 19.07, "longitude": 72.87})
    assert r.status_code == 503


def test_predict_404_when_no_cell_in_range(monkeypatch):
    class Empty:
        def lookup(self, lat, lon):
            return None
    monkeypatch.setattr(app_module, "hazard_grid", Empty())
    r = client.post("/predict", json={"latitude": 19.07, "longitude": 72.87})
    assert r.status_code == 404
