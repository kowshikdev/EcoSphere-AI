# CLAUDE.md — EcoSphere AI

## What this is

Explainable AI for climate-smart housing: scores housing safety against
climate hazards (flood, heatwave, drought) with SHAP explanations and safe-zone
recommendations.

Accepted at CIS 2025 (6th Congress on Intelligent Systems) and published in
Springer LNNS (SCOPUS-indexed).

## ⚠️ Reality check before you start

**The README describes a system this repo does not contain.** It claims Vertex
AI, BigQuery, Cloud Run, Google Earth Engine, a Next.js frontend, and a Gemini
chatbot. What is actually here:

- `app.py` — ~140 lines of Python, the entire backend
- `climate_safe_housing_model.pkl` — a pre-trained XGBoost model, no training code
- `Ne_10m_data/` — Natural Earth shapefiles
- `safe_zones.csv`, `safe_zones_landonly.csv`
- `package.json` with no frontend source

There is no cloud infrastructure, no training pipeline, no frontend, and no
chatbot in this repository. **The paper is the asset here; the code is a demo.**

## Stack (as actually present)

FastAPI · geopandas / shapely / pyproj / fiona / rtree · joblib + XGBoost `.pkl`

## Running

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Geospatial deps (`fiona`, `rtree`, `pyproj`, `geopandas==0.14.4`) are the usual
install pain — on Windows expect to need wheels or conda.

## Known issues

- No training code — the `.pkl` cannot be reproduced or retrained from this repo.
- No tests, no CI, no LICENSE.
- Deps pinned to mid-2024.
- Only 4 commits, all on 2025-08-17.

## If you're scaling this

This is effectively a rewrite, not an enhancement. The valuable parts to carry
forward are the published methodology and the hazard-scoring approach. Rebuilding
would mean: recover or rewrite the training pipeline, make the model reproducible,
then decide whether the cloud architecture in the README is worth actually
building. Don't leave the README claiming infrastructure that isn't here.
