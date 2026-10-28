"""EXP-004 data table: one row per CONUS wildfire with at-discovery features and the outcome.

Reads the FPA FOD 7th edition (SQLite), assigns each fire to a NIFC GACC (point in polygon), and samples gridMET fire
weather on the day BEFORE discovery at the fire's grid cell (erc, bi, fm1000, vpd, vs, th). Alaska (AICC) is dropped
(gridMET covers CONUS only). Fields assigned after discovery (cause, containment, MTBS/ICS-209 ids, complex, fire code)
are not read. Output (too large for the synced project): <data root>/fpa_fod/fod_features.parquet.

    python build.py
"""
from __future__ import annotations
import json, os, sqlite3, time
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
import shapely
from shapely.geometry import shape

DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "fpa_fod"
DB = DATA / "fpa_fod_7th" / "sqlite" / "Data" / "FPA_FOD_20260615.sqlite"
GACC = DATA / "gacc" / "nifc_gacc_boundaries.geojson"
GRIDMET = DATA / "gridmet"
WEATHER = ["erc", "bi", "fm1000", "vpd", "vs", "th"]
OUT = DATA / "fod_features.parquet"


def load_fires() -> pd.DataFrame:
    q = ("select FOD_ID, FIRE_YEAR, DISCOVERY_DATE, DISCOVERY_DOY, LATITUDE, LONGITUDE, FIRE_SIZE, "
         "NWCG_REPORTING_AGENCY, OWNER_DESCR, STATE from Fires")
    f = pd.read_sql(q, sqlite3.connect(DB))
    f["date"] = pd.to_datetime(f.DISCOVERY_DATE - 2440587.5, unit="D").dt.normalize()   # Julian day number -> date
    return f.drop(columns="DISCOVERY_DATE")


def add_gacc(f: pd.DataFrame) -> pd.DataFrame:
    f["gacc"] = None
    for feat in json.load(open(GACC))["features"]:
        poly = shape(feat["geometry"]); shapely.prepare(poly)
        m = f.gacc.isna().to_numpy() & shapely.contains_xy(poly, f.LONGITUDE.to_numpy(), f.LATITUDE.to_numpy())
        f.loc[m, "gacc"] = feat["properties"]["GACCAbbreviation"]
    return f


def add_weather(f: pd.DataFrame) -> pd.DataFrame:
    """gridMET value on the day before discovery at the nearest grid cell (NaN off-grid or missing)."""
    prev = f.date - pd.Timedelta(days=1)
    with xr.open_dataset(GRIDMET / "erc" / "erc_2000.nc", mask_and_scale=False) as ds:
        lat0, dlat = float(ds.lat[0]), float(ds.lat[1] - ds.lat[0])
        lon0, dlon = float(ds.lon[0]), float(ds.lon[1] - ds.lon[0])
        nlat, nlon = ds.sizes["lat"], ds.sizes["lon"]
    li = np.rint((f.LATITUDE.to_numpy() - lat0) / dlat).astype(int)
    lo = np.rint((f.LONGITUDE.to_numpy() - lon0) / dlon).astype(int)
    on = (li >= 0) & (li < nlat) & (lo >= 0) & (lo < nlon)
    for v in WEATHER:
        out = np.full(len(f), np.nan, dtype=np.float32)
        for y in sorted(prev.dt.year.unique()):
            path = GRIDMET / v / f"{v}_{y}.nc"
            m = on & (prev.dt.year == y).to_numpy()
            if not m.any() or not path.exists():
                continue
            with xr.open_dataset(path, mask_and_scale=False) as ds:
                a = ds[list(ds.data_vars)[0]]
                scale, offset, fill = float(a.attrs.get("scale_factor", 1)), float(a.attrs.get("add_offset", 0)), a.attrs.get("_FillValue")
                arr = a.values                                  # (day, lat, lon), stored integers
            di = (prev[m] - pd.Timestamp(f"{y}-01-01")).dt.days.to_numpy()
            raw = arr[di, li[m], lo[m]].astype(np.float32)
            if fill is not None:
                raw[arr[di, li[m], lo[m]] == fill] = np.nan
            out[m] = raw * scale + offset
            del arr
        f[v] = out
        print(f"  {v}: {np.isfinite(out).mean():.1%} of fires with a value", flush=True)
    return f


def main():
    t0 = time.time()
    f = load_fires(); print(f"{len(f):,} fires read ({time.time() - t0:.0f} s)", flush=True)
    f = add_gacc(f)
    f = f[f.gacc.notna() & (f.gacc != "AICC")].reset_index(drop=True)
    print(f"{len(f):,} CONUS fires in a GACC ({time.time() - t0:.0f} s)", flush=True)
    f = add_weather(f)
    f["large100"] = f.FIRE_SIZE >= 100
    f["large300"] = f.FIRE_SIZE >= 300
    f.to_parquet(OUT, index=False)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.0f} MB, {len(f):,} rows) in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
