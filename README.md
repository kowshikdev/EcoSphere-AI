# EcoSphere AI: Explainable AI for Climate-Smart Housing

[![Published](https://img.shields.io/badge/CIS%202025-Springer%20LNNS%20vol.%201825-brightgreen)](https://doi.org/10.1007/978-3-032-18132-9_17)
[![DOI](https://img.shields.io/badge/DOI-10.1007%2F978--3--032--18132--9__17-blue)](https://doi.org/10.1007/978-3-032-18132-9_17)
[![CI](https://github.com/kowshikdev/EcoSphere-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/kowshikdev/EcoSphere-AI/actions/workflows/ci.yml)

A small FastAPI service that scores a location's housing safety against climate hazards
(**flood, heat, drought**), explains the score with SHAP, and suggests nearby safe zones.

This repository is the **demo backend** that accompanies the paper below. It is not the full
system described in the paper: there is no frontend, no cloud deployment, and the model
training pipeline is not included (see [Limitations](#limitations)).

## Citation

K. Padala, R. Thota, P. T. S. Sathwik, B. Dhanush, J. Divya Udayan.
**"Explainable AI for Climate-Smart Housing: A Multi-hazard Recommendation System Using XGBoost
and Cloud Technologies."** In *CIS 2025*, Springer *Lecture Notes in Networks and Systems*,
vol. 1825, pp. 230–243. Published online 1 May 2026.
doi:[10.1007/978-3-032-18132-9_17](https://doi.org/10.1007/978-3-032-18132-9_17)

```bibtex
@inproceedings{padala2026ecosphere,
  author    = {Padala, Kowshik and Thota, R. and Sathwik, P. T. S. and Dhanush, B. and Divya Udayan, J.},
  title     = {Explainable AI for Climate-Smart Housing: A Multi-hazard Recommendation System Using XGBoost and Cloud Technologies},
  booktitle = {Proceedings of the 6th Congress on Intelligent Systems (CIS 2025)},
  series    = {Lecture Notes in Networks and Systems},
  volume    = {1825},
  pages     = {230--243},
  publisher = {Springer},
  year      = {2026},
  doi       = {10.1007/978-3-032-18132-9_17}
}
```

**Paper vs. this repo.** The paper's recommender uses XGBoost; the pickled model in this demo
is a scikit-learn `LogisticRegression` (see [Limitations](#limitations)). The numbers reported
in the paper come from the paper's pipeline, not from this repository.

## What it does

`POST /predict` with a latitude/longitude and optional hazard weights:

1. Rejects out-of-range input (422) and short-circuits points in the ocean
   (Natural Earth 10m ocean polygons).
2. Looks up flood, heat and drought risk scores (each in [0, 1]) for the nearest 0.5° cell of a
   precomputed hazard grid built from Google Earth Engine datasets
   (see [data/README.md](data/README.md)).
3. Combines them into a weighted Climate Risk Index (CRI).
4. Classifies the location as safe / risky with a scikit-learn `LogisticRegression`.
5. Returns SHAP (`LinearExplainer`) feature contributions for that prediction.
6. For risky locations, returns the 3 nearest safe zones from `safe_zones.csv` (haversine distance).

`POST /chat` is a thin proxy to a Groq-hosted LLM (default `llama-3.3-70b-versatile`) with a
climate-housing system prompt. It is optional and needs `GROQ_API_KEY`.

Both endpoints are per-IP rate limited (`slowapi`: 30/min `/predict`, 10/min `/chat`;
in-memory, single-process).

## Stack

FastAPI · scikit-learn · SHAP · geopandas / shapely · SciPy (nearest-cell lookup) · Groq · slowapi

Hazard data (offline, via Google Earth Engine): JRC Global Surface Water, MODIS MOD11A2 land
surface temperature, SPEIbase.

## Getting started

```bash
pip install -r requirements-dev.txt     # requirements.txt for runtime only
```

Geospatial dependencies (`fiona`, `rtree`, `pyproj`, `geopandas`) can be painful on Windows;
use prebuilt wheels or conda. CI runs on Ubuntu with plain pip.

**Generate the hazard grid first.** `/predict` returns `503` until `data/hazard_grid.csv`
exists, by design: the API never falls back to made-up risk values. See
[data/README.md](data/README.md) for the two-step build (needs an Earth Engine account).

```bash
cp .env.example .env     # optional: GROQ_API_KEY for /chat
uvicorn app:app --reload
pytest tests/            # no network or Earth Engine needed (tests use a synthetic grid)
```

Example:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' \
  -d '{"latitude": 19.07, "longitude": 72.87, "flood_weight": 0.4, "heat_weight": 0.3, "drought_weight": 0.3}'
```

## Repository layout

```
app.py                          FastAPI app (/predict, /chat)
hazards.py                      hazard-grid loader, nearest-cell lookup, CRI
scripts/export_hazard_grid.py   Earth Engine export of raw hazard values
scripts/build_hazard_grid.py    normalise raw values to the [0, 1] grid
data/README.md                  hazard data provenance
climate_safe_housing_model.pkl  pre-trained scikit-learn LogisticRegression
safe_zones*.csv                 candidate safe-zone coordinates
Ne_10m_data/                    Natural Earth ocean polygons
tests/                          pytest suite
```

## Limitations

- **The model is a scikit-learn `LogisticRegression` on `(latitude, longitude, occurrence)`.**
  The training code for `climate_safe_housing_model.pkl` is not in this repo, so the model
  cannot be reproduced here and no accuracy/AUC figure is claimed. Results reported in the
  paper are not reproduced by this repository.
- **Known feature-scale mismatch.** The model's third input, `occurrence`, was fit on values
  ranging roughly -52 to 0.4 (see `safe_zones.csv`), whereas the API feeds it the CRI, which
  lies in [0, 1]. Predictions and SHAP attributions should therefore be treated as a demo of
  the pipeline, not as calibrated risk estimates. Fixing this requires retraining on the same
  features the API serves.
- **Flood risk is a proxy** (historical surface-water frequency), not a hydrological flood model.
- Grid resolution is 0.5° (~55 km); it cannot distinguish neighbourhoods.
- Hazard normalisation and averaging windows are choices made in this repo, documented in
  `scripts/build_hazard_grid.py` and `data/README.md`.
- The Earth Engine export script has not yet been run end-to-end; the committed tests cover
  the grid lookup, normalisation and API using a synthetic test grid only.
- No frontend is included. Earlier screenshots of a UI are not shown because that UI is not
  part of this repository.
- Rate limits are in-memory and per process.

## Authors

Kowshik Padala, Rahul Thota, Teja Sai Sathwik P, Dhanush B, Divya Udayan J.
Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Amritapuri, India.

## License

MIT. See [LICENSE](LICENSE).
