"""Sample groundwater depth and soil moisture for every case, using Google Earth Engine.

  wtd_m                       long-term water-table depth, ~1 km (GLOBGM v1.0 steady state, Verkaik et al. 2024).
                              Modelled, not measured, and constant in time.
  sm_0_28cm, sm_28_100cm,     volumetric soil water on the day BEFORE the case (ERA5-Land, ~11 km), so that
  sm_100_289cm                rain on the day itself is not counted twice.

Easiest: open research/earth_engine.ipynb in Google Colab and press run. On your own computer:
    pip install earthengine-api
    earthengine authenticate
    python research/src/earth_engine_features.py --project YOUR_PROJECT_ID
then run extra_predictors.py again, which picks up research/data/earth_engine.csv automatically.
"""
import argparse
import os

import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
COLUMNS = ["wtd_m", "sm_0_28cm", "sm_28_100cm", "sm_100_289cm"]
CHUNK = 200


def sample(ee, rows):
    era = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    wtd = ee.Image("projects/sat-io/open-datasets/GLOBGM/STEADY-STATE/globgm-wtd-ss").select([0], ["wtd_m"])

    def one(f):
        day = ee.Date(f.get("date"))
        im = ee.Image(era.filterDate(day.advance(-1, "day"), day).first())
        # layers 1 (0-7 cm) and 2 (7-28 cm) weighted by thickness
        top = im.expression("(7 * a + 21 * b) / 28", {"a": im.select("volumetric_soil_water_layer_1"),
                                                      "b": im.select("volumetric_soil_water_layer_2")}).rename("sm_0_28cm")
        soil = top.addBands(im.select(["volumetric_soil_water_layer_3", "volumetric_soil_water_layer_4"],
                                      ["sm_28_100cm", "sm_100_289cm"]))
        # a mean over a few km: catalogue positions are uncertain by up to 5 km, and coastal
        # points can fall just outside a land cell
        area = f.geometry().buffer(5000)
        vals = soil.reduceRegion(ee.Reducer.mean(), area, 5000).combine(wtd.reduceRegion(ee.Reducer.mean(), area, 1000))
        return ee.Feature(None, vals).set("id", f.get("id"))

    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"id": str(r.id), "date": r.date})
                                for r in rows.itertuples()])
    return [ft["properties"] for ft in pts.map(one).getInfo()["features"]]


def sample_safely(ee, rows):
    """Split a chunk that is too heavy (time-out or memory limit) into halves."""
    try:
        return sample(ee, rows)
    except ee.EEException as e:
        busy = any(w in str(e).lower() for w in ("timed out", "memory", "too many", "too large"))
        if not busy or len(rows) < 10:
            raise
        half = len(rows) // 2
        return sample_safely(ee, rows.iloc[:half]) + sample_safely(ee, rows.iloc[half:])


def run(project):
    """Sample every case and return the path of the finished table. Can be stopped and started again."""
    import ee
    ee.Initialize(project=project)
    df = pd.read_csv(os.path.join(DATA, "dataset.csv"), dtype={"id": str})
    out = os.path.join(DATA, "earth_engine.csv")
    got = pd.read_csv(out, dtype={"id": str}) if os.path.exists(out) else pd.DataFrame(columns=["id"] + COLUMNS)
    todo = df[~df.id.isin(got.id)]  # resumable: finished chunks are kept
    for k in range(0, len(todo), CHUNK):
        part = pd.DataFrame(sample_safely(ee, todo.iloc[k:k + CHUNK])).reindex(columns=["id"] + COLUMNS)
        got = part if got.empty else pd.concat([got, part], ignore_index=True)
        got.to_csv(out, index=False)
        print(f"{len(got)}/{len(df)} cases", flush=True)
    print(got[COLUMNS].astype(float).describe().round(3))
    print("share of cases with a value:")
    print(got[COLUMNS].notna().mean().round(3))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    run(ap.parse_args().project)
