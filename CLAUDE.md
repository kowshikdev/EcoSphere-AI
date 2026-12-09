# CLAUDE.md — EcoSphere AI

## What this is

Explainable AI for climate-smart housing: scores housing safety against climate hazards
(flood, heat, drought) with SHAP explanations and safe-zone recommendations.

Published at CIS 2025 (6th Congress on Intelligent Systems), Springer LNNS vol. 1825,
pp. 230–243, doi:10.1007/978-3-032-18132-9_17 (SCOPUS-indexed). **The paper is the primary artifact; this repo is a demo backend.** The
README describes only what is here (FastAPI service, no frontend, no cloud infra).

## Stack

FastAPI · geopandas / shapely / pyproj / fiona / rtree · scipy (`cKDTree` hazard lookup) ·
joblib + scikit-learn `.pkl` (a `LogisticRegression`, features `latitude, longitude,
occurrence`) · shap (`LinearExplainer`) · groq (`/chat`) · slowapi (per-IP limits).

## Layout

- `app.py` — `/predict`, `/chat`
- `hazards.py` — loads `data/hazard_grid.csv`, nearest-cell lookup (60 km cutoff), `compute_cri`
- `scripts/export_hazard_grid.py` — Earth Engine export (JRC GSW, MODIS MOD11A2, SPEIbase). **Never run against live EE yet.**
- `scripts/build_hazard_grid.py` — raw values → [0, 1] grid (robust min-max)
- `data/README.md` — provenance; `data/hazard_grid.csv` is not committed yet
- `tests/conftest.py` — writes a **synthetic** grid to a temp dir for tests only

## Running

```bash
pip install -r requirements-dev.txt
pytest tests/          # no network / EE needed
uvicorn app:app --reload
```

`/predict` returns 503 if `data/hazard_grid.csv` is missing (deliberate: no fake fallback)
and 404 if no grid cell is within 60 km. `/chat` degrades to a friendly JSON error without
`GROQ_API_KEY`. Geospatial deps are the usual Windows install pain; CI runs Ubuntu.

## Open work (in priority order)

1. **Generate the real hazard grid** — needs an Earth Engine-authorised GCP project; run the
   two scripts in `data/README.md`, record export date/versions there.
2. **Training pipeline + `occurrence` mismatch (coupled).** The `.pkl` was fit on `occurrence`
   ≈ -52…0.4 (mean -8.5, from `safe_zones.csv`), but `/predict` feeds it the CRI in [0, 1].
   Real hazard data does not fix this by itself: the model must be retrained on the feature
   the API serves. Blocked on: how the paper defined the safe/risky **label** (`safe_zones.csv`
   has only coordinates + `occurrence`; the model predicts "safe" for ~99.97% of its rows,
   so it is the positive class only), and what `occurrence` originally encoded. Do not invent a
   label rule from CRI — that would be circular and not match the paper.
3. ~~Paper title + DOI into the README citation~~ done (LNNS vol. 1825, doi:10.1007/978-3-032-18132-9_17).
4. Screenshots of real outputs once 1–2 are done. `Results.png`/`User.png` show a UI that is
   not in this repo and values from the old fake formula; they are unreferenced.

## Other known issues

- Rate limits are in-memory, per process.
- Deps pinned to mid-2024 except `shap`/`groq`/`scikit-learn`/`slowapi`. The `.pkl` was
  pickled under scikit-learn 1.5.2 (newer versions warn on load).
