"""EXP-003 data: Caravan v1.6 (US and Canadian basins of the CAMELS and HYSETS subsets) and HydroBASINS level-3 regions.

Components
  caravan   resumable download of Caravan-nc.tar.gz (Zenodo record 15529786, CC BY 4.0, 24.8 GB; the release is a
            single archive), then extraction of the US and Canadian parts: attributes, licences and netCDF time series of the
            'camels' and 'hysets' subsets (HYSETS also holds 46 Mexican gauges; those are dropped after extraction using
            attributes_other_hysets.csv). The archive is not needed after extraction (design limited to US + Canada).
  hybas     HydroBASINS v1c level-3 polygons (Lehner & Grill 2013) for North America ('na') and the Arctic ('ar', incl.
            Alaska and northern Canada), 6 MB -> hydrobasins/hybas_{na,ar}_lev03_v1c.shp
  huc2      (superseded by hybas for the US + Canada design) USGS WBD HU2 polygons of CONUS -> huc2.geojson

    python fetch.py --only hybas
    python fetch.py --only caravan [--skip-download]

Data root: $REGIMECRC_DATA (default ~/Academy/Research/Project/2026/RegimeCRC/dataset) / caravan. No account needed.
"""
from __future__ import annotations
import argparse, json, os, subprocess, tarfile
from pathlib import Path
import pandas as pd, requests

DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
ZEN = "https://zenodo.org/records/15529786/files/Caravan-nc.tar.gz?download=1"
WBD = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/1/query"
KEEP = ("Caravan-nc/attributes/camels/", "Caravan-nc/attributes/hysets/", "Caravan-nc/licenses/camels/",
        "Caravan-nc/licenses/hysets/", "Caravan-nc/timeseries/netcdf/camels/", "Caravan-nc/timeseries/netcdf/hysets/")


def step_huc2():
    feats = []
    for h in range(1, 19):
        r = requests.get(WBD, params={"where": f"huc2='{h:02d}'", "outFields": "huc2,name", "returnGeometry": "true",
                                      "outSR": 4326, "maxAllowableOffset": 0.01, "f": "geojson"}, timeout=300)
        r.raise_for_status()
        feats += r.json()["features"]
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "huc2.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"wrote huc2.geojson ({len(feats)} regions, {(DATA / 'huc2.geojson').stat().st_size / 1e6:.1f} MB)")


def step_hybas():
    import zipfile, io
    out = DATA / "hydrobasins"; out.mkdir(parents=True, exist_ok=True)
    for r in ("na", "ar"):
        z = requests.get(f"https://data.hydrosheds.org/file/hydrobasins/standard/hybas_{r}_lev03_v1c.zip", timeout=300)
        z.raise_for_status()
        zipfile.ZipFile(io.BytesIO(z.content)).extractall(out)
    print("HydroBASINS level 3:", sorted(p.name for p in out.glob("*.shp")))


def step_caravan(skip_download=False):
    arc = DATA / "Caravan-nc.tar.gz"
    if not skip_download:
        subprocess.run(["curl", "-L", "-C", "-", "--retry", "50", "--retry-delay", "15", "-o", str(arc), ZEN], check=True)
    n = 0
    with tarfile.open(arc, "r|gz") as t:                                  # one sequential pass, CAMELS + HYSETS only
        for m in t:
            if m.name.startswith(KEEP):
                t.extract(m, DATA, filter="data")
                n += 1
    us = pd.read_csv(DATA / "Caravan-nc/attributes/hysets/attributes_other_hysets.csv")
    drop = us.loc[~us.country.isin(["United States of America", "Canada"]), "gauge_id"]
    for g in drop:
        (DATA / "Caravan-nc/timeseries/netcdf/hysets" / f"{g}.nc").unlink(missing_ok=True)
    print(f"extracted {n} members; dropped {len(drop)} Mexican HYSETS series")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="hybas,caravan")
    ap.add_argument("--skip-download", action="store_true")
    a = ap.parse_args()
    comps = a.only.split(",")
    if "huc2" in comps:
        step_huc2()
    if "hybas" in comps:
        step_hybas()
    if "caravan" in comps:
        step_caravan(a.skip_download)


if __name__ == "__main__":
    main()
