"""Step 1/2: export raw hazard values on a 0.5 degree global grid from Google Earth Engine.

    pip install -r requirements-data.txt
    earthengine authenticate
    python scripts/export_hazard_grid.py --project YOUR_GCP_PROJECT

Starts an Earth Engine export task (CSV to Google Drive). Download the CSV to
data/raw_hazards.csv, then run scripts/build_hazard_grid.py.

Datasets (see data/README.md for the full provenance record):
  flood    JRC/GSW1_4/GlobalSurfaceWater   band 'occurrence' (% of time water, 1984-2021)
  heat     MODIS/061/MOD11A2               band 'LST_Day_1km' (K * 0.02), mean over --lst-start..--lst-end
  drought  CSIC/SPEI/2_10                  band 'SPEI_12_month', mean over --spei-start..--spei-end

STATUS: not yet run against live Earth Engine -- asset/band names were checked
against the public catalog pages only. Expect to tune reduceResolution /
export scale if the task times out.
"""
import argparse

import ee

CELL_DEG = 0.5
CRS_TRANSFORM = [CELL_DEG, 0, -180, 0, -CELL_DEG, 90]


def build_image(lst_start, lst_end, spei_start, spei_end):
    flood = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0).rename("flood_occurrence_pct")

    lst = (ee.ImageCollection("MODIS/061/MOD11A2").filterDate(lst_start, lst_end)
           .select("LST_Day_1km").mean().multiply(0.02).subtract(273.15).rename("lst_day_c"))

    spei = (ee.ImageCollection("CSIC/SPEI/2_10").filterDate(spei_start, spei_end)
            .select("SPEI_12_month").mean().rename("spei12_mean"))

    # Aggregate each source from native resolution to the 0.5 deg grid by mean.
    def to_grid(img, native_scale):
        return (img.setDefaultProjection("EPSG:4326", None, native_scale)
                .reduceResolution(ee.Reducer.mean(), bestEffort=True, maxPixels=65536)
                .reproject(crs="EPSG:4326", crsTransform=CRS_TRANSFORM))

    return ee.Image.cat([to_grid(flood, 30), to_grid(lst, 1000), to_grid(spei, 55660)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True, help="Earth Engine-enabled Google Cloud project id")
    p.add_argument("--lst-start", default="2015-01-01")
    p.add_argument("--lst-end", default="2024-12-31")
    p.add_argument("--spei-start", default="2013-01-01")
    p.add_argument("--spei-end", default="2022-12-31")
    p.add_argument("--description", default="ecosphere_raw_hazards")
    args = p.parse_args()

    ee.Initialize(project=args.project)
    img = build_image(args.lst_start, args.lst_end, args.spei_start, args.spei_end)

    # Cells where any band is masked (e.g. ocean for LST) are dropped (dropNulls),
    # so the output is land cells only.
    samples = img.sample(region=ee.Geometry.Rectangle([-180, -90, 180, 90], "EPSG:4326", False),
                         crs="EPSG:4326", crsTransform=CRS_TRANSFORM,
                         geometries=True, dropNulls=True)

    def add_latlon(f):
        c = f.geometry().centroid(1).coordinates()
        return ee.Feature(None, {
            "latitude": c.get(1), "longitude": c.get(0),
            "flood_occurrence_pct": f.get("flood_occurrence_pct"),
            "lst_day_c": f.get("lst_day_c"),
            "spei12_mean": f.get("spei12_mean"),
        })

    task = ee.batch.Export.table.toDrive(collection=samples.map(add_latlon), description=args.description,
                                         fileFormat="CSV",
                                         selectors=["latitude", "longitude", "flood_occurrence_pct",
                                                    "lst_day_c", "spei12_mean"])
    task.start()
    print(f"Started export task {task.id}. Track it at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
