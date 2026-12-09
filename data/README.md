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

## Data licences and attribution

The MIT licence of this repository covers the code only. The datasets keep their own terms:

| Dataset | Licence / terms | Attribution |
| --- | --- | --- |
| JRC Global Surface Water | Free to use with attribution (EC JRC / Copernicus) | Pekel, J.-F., Cottam, A., Gorelick, N., Belward, A. S. (2016). High-resolution mapping of global surface water and its long-term changes. *Nature* 540, 418–422. Source: EC JRC/Google. |
| MODIS MOD11A2 v061 | NASA EOSDIS open data, no restrictions | Wan, Z., Hook, S., Hulley, G. (2021). MODIS/Terra LST/E 8-Day L3 Global 1km SIN Grid V061. NASA LP DAAC. |
| SPEIbase v2.10 | CC BY 4.0 (as listed in the Earth Engine catalog; confirm on the DIGITAL.CSIC record) | Beguería, S., Vicente-Serrano, S. M., et al. SPEIbase v2.10, DIGITAL.CSIC. |
| Natural Earth (`Ne_10m_data/`) | Public domain | Made with Natural Earth. |

If `hazard_grid.csv` is ever committed, keep this attribution table with it.

## Known caveats

- Flood risk here is a **proxy**: historical surface-water frequency, not modelled flood hazard
  (no return periods, no river/coastal flood model).
- Averaging 30 m water occurrence over a ~55 km cell dilutes localised water bodies.
- The averaging periods and normalisation are choices made for this repo; confirm they match
  the paper's methodology before quoting results.
- Record the export date and the exact dataset versions here after the first real run.
