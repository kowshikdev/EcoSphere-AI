# Hazard grid provenance

`hazard_grid.csv` is **not committed yet**. Without it `/predict` returns 503 rather than
inventing numbers. Generate it:

```bash
pip install -r requirements-data.txt
earthengine authenticate
python scripts/export_hazard_grid.py --project <your-gcp-project>   # starts an EE export to Drive
# download the CSV from Drive to data/raw_hazards.csv, then:
python scripts/build_hazard_grid.py
```

Output columns: `latitude, longitude, flood, heat, drought` (0.5 deg cell centres, land only,
each hazard a risk score in [0, 1], higher = riskier).

## Sources

| Hazard | Dataset | Earth Engine id | Band | Aggregation |
| --- | --- | --- | --- | --- |
| Flood | JRC Global Surface Water v1.4 (Landsat, 1984-2021) | `JRC/GSW1_4/GlobalSurfaceWater` | `occurrence` (%) | mean over 0.5 deg cell |
| Heat | MODIS Terra LST/Emissivity 8-day 1 km, v061 | `MODIS/061/MOD11A2` | `LST_Day_1km` (x0.02 K) | mean 2015-2024, then mean over cell, in deg C |
| Drought | SPEIbase v2.10 | `CSIC/SPEI/2_10` | `SPEI_12_month` | mean 2013-2022, then mean over cell |

Normalisation to [0, 1]: see the docstring of `scripts/build_hazard_grid.py`.

## Known caveats

- Flood risk here is a **proxy**: historical surface-water frequency, not modelled flood hazard
  (no return periods, no river/coastal flood model).
- Averaging 30 m water occurrence over a ~55 km cell dilutes localised water bodies.
- The averaging periods and normalisation are choices made for this repo; confirm they match
  the paper's methodology before quoting results.
- Record the export date and the exact dataset versions here after the first real run.
