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

- `app.py` — ~150 lines of Python, the entire backend
- `climate_safe_housing_model.pkl` — a pre-trained **scikit-learn
  `LogisticRegression`** (not XGBoost, despite both the README and this file's
  earlier version claiming it — confirmed by loading the pickle directly), no
  training code
- `Ne_10m_data/` — Natural Earth shapefiles
- `safe_zones.csv`, `safe_zones_landonly.csv`
- `package.json` with no frontend source

There is no cloud infrastructure, no training pipeline, no frontend, and no
chatbot in this repository. **The paper is the asset here; the code is a demo.**

## Stack (as actually present)

FastAPI · geopandas / shapely / pyproj / fiona / rtree · joblib + scikit-learn
`.pkl` · shap (real `LinearExplainer` on `/predict`) · groq (chat endpoint,
replaced a Vertex AI/Gemini integration that required a GCP service account
nobody had and called a Vertex API shape that doesn't exist) · slowapi
(per-IP rate limiting on `/predict`, `/chat`)

## Running

```bash
pip install -r requirements-dev.txt   # or requirements.txt for runtime-only
uvicorn app:app --reload
pytest tests/                          # 9 smoke tests, no external calls
```

Geospatial deps (`fiona`, `rtree`, `pyproj`, `geopandas==0.14.4`) are the usual
install pain — on Windows expect to need wheels or conda; CI runs Ubuntu where
plain pip wheels work. `/chat` degrades to a friendly JSON error (not a crash)
if `GROQ_API_KEY` isn't set (see `.env.example`); `/predict` needs no key at
all. CI (`.github/workflows/ci.yml`) runs the test suite on push/PR to `main`.

## Known issues

- No training code — the `.pkl` cannot be reproduced or retrained from this repo.
- **Train/serve feature-scale mismatch on `occurrence`.** `safe_zones.csv`
  (presumably close to what the model was trained on) has `occurrence`
  ranging roughly -52 to 0.4, mean -8.5. But `/predict` feeds the model a live
  `occurrence` computed as a weighted sum of three values each in `[0, 1)` —
  always near the extreme positive edge of what the model has ever seen.
  Confirmed via the SHAP explanation: the `occurrence` contribution dwarfs
  `latitude`/`longitude` and swings the score by roughly the entire base
  value, for what should be a small-magnitude feature. This means live
  predictions may carry little real signal even though the model itself is
  legitimate — the gap is in what's fed to it, not the model. No training
  code exists to confirm what `occurrence` was actually supposed to encode.
  Not fixed — needs a decision from whoever has (or can reconstruct) the
  original training pipeline.
- Rate limits (`30/min` on `/predict`, `10/min` on `/chat`) are in-memory and
  per-process — reset on restart, and don't share state across instances if
  this is ever scaled horizontally. Fine for the current single-instance demo.
- Deps pinned to mid-2024 except `shap`/`groq`/`scikit-learn`/`slowapi`,
  pinned when added.
- Only a handful of commits, all from mid-2025.

## If you're scaling this

This is effectively a rewrite, not an enhancement. The valuable parts to carry
forward are the published methodology and the hazard-scoring approach. Rebuilding
would mean: recover or rewrite the training pipeline, make the model reproducible,
then decide whether the cloud architecture in the README is worth actually
building. Don't leave the README claiming infrastructure that isn't here.
