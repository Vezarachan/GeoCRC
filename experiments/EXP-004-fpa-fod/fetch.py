#!/usr/bin/env python
"""EXP-004 US wildfire escalated initial attack (FPA FOD 7th ed.): resumable, cached downloader.

Usage
  python fetch.py --out /data/exp004                     # fod + gacc + gridmet (core vars) + summary
  python fetch.py --out sample --sample                  # tiny test pull (< 2 MB)
  python fetch.py --out /data/exp004 --only gridmet --gridmet-vars erc,bi,fm100,fm1000,vpd,vs,th,rmin,tmmx,pr
  python fetch.py --out /data/exp004 --only attributes   # FPA FOD-Attributes (v6-based, 1992-2020, ~5 GB)
  python fetch.py --out /data/exp004 --only wfigs        # NIFC WFIGS incident points (2014+; robustness only)

Components (see DATA.md)
  fod         FPA FOD 7th ed. (RDS-2013-0009.7, 1992-2024): SQLite zip (230 MB) + metadata + supplements
              (--fod-formats sqlite,gpkg,gdb,accdb)
  gacc        NIFC National GACC boundaries (FeatureServer -> GeoJSON, full resolution ~23 MB)
  gridmet     gridMET annual NetCDF <var>_<YYYY>.nc (default 1991-2024; core vars ~0.5 GB/yr)
  summary     server-side counts of FOD fires per GACC x year x size class (ArcGIS statistics; needs shapely)
  attributes  Zenodo 8381129 FPA FOD-Attributes per-year CSVs (opt-in)
  wfigs       NIFC WFIGS_Incident_Locations wildfire records, paged JSON (opt-in)

No credentials are needed. Every file goes to <name>.part first and is renamed when complete, so reruns
resume (HTTP Range) and skip finished files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger("exp004")
UA = {"User-Agent": "Mozilla/5.0 (research data fetch; RegimeCRC EXP-004)"}

RDS = "https://www.fs.usda.gov/rds/archive/products/RDS-2013-0009.7/"
RDS_FILES = {"sqlite": "RDS-2013-0009.7_Data_Format4_SQLITE.zip", "gpkg": "RDS-2013-0009.7_Data_Format3_GPKG.zip",
             "gdb": "RDS-2013-0009.7_Data_Format2_GDB.zip", "accdb": "RDS-2013-0009.7_Data_Format1_ACCDB.zip"}
RDS_AUX = ["RDS-2013-0009.7_Metadata_Fileindex.zip", "RDS-2013-0009.7_Supplements.zip"]
EDW = "https://apps.fs.usda.gov/arcx/rest/services/EDW/EDW_FireOccurrenceCurrentEdition_01/MapServer/0/query"
GACC = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
        "DMP_NationalGACCBoundaries_Public/FeatureServer/0/query")
WFIGS = ("https://services3.arcgis.com/T4QMspbfLg3qTGWY/arcgis/rest/services/"
         "WFIGS_Incident_Locations/FeatureServer/0/query")
GRIDMET = "https://www.northwestknowledge.net/metdata/data/{v}_{y}.nc"
NCSS = "http://thredds.northwestknowledge.net:8080/thredds/ncss/agg_met_{v}_1979_CurrentYear_CONUS.nc"
GRIDMET_NAMES = {"erc": "daily_mean_energy_release_component-g", "bi": "daily_mean_burning_index_g",
                 "vs": "daily_mean_wind_speed", "vpd": "daily_mean_vapor_pressure_deficit",
                 "fm100": "dead_fuel_moisture_100hr", "fm1000": "dead_fuel_moisture_1000hr",
                 "th": "daily_mean_wind_direction", "rmin": "daily_minimum_relative_humidity",
                 "tmmx": "daily_maximum_temperature", "pr": "precipitation_amount"}
ZENODO_ATTR = "https://zenodo.org/api/records/8381129"


# ----------------------------------------------------------------------------- helpers
def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(UA)
    retry = Retry(total=6, connect=6, read=6, backoff_factor=2,
                  status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "HEAD", "POST"])
    s.mount("https://", HTTPAdapter(max_retries=retry))
    s.mount("http://", HTTPAdapter(max_retries=retry))
    return s


def download(s, url: str, dest: Path, tries: int = 6, check=None) -> Path | None:
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for k in range(tries):
        pos = part.stat().st_size if part.exists() else 0
        h = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with s.get(url, headers=h, stream=True, timeout=(30, 900)) as r:
                if r.status_code == 404:
                    log.warning("404 %s", url)
                    return None
                if r.status_code == 416:
                    break
                r.raise_for_status()
                mode = "ab" if (pos and r.status_code == 206) else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except Exception as e:  # noqa: BLE001
            wait = min(300, 5 * 2 ** k)
            log.warning("retry %d/%d %s (%s); sleep %ds", k + 1, tries, url, e, wait)
            time.sleep(wait)
    else:
        raise RuntimeError(f"failed: {url}")
    if check is not None and not check(part):
        part.unlink(missing_ok=True)
        raise RuntimeError(f"content check failed: {url}")
    part.rename(dest)
    log.info("ok %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def arcgis(s, url: str, params: dict, post: bool = False, tries: int = 6) -> dict:
    for k in range(tries):
        try:
            r = (s.post(url, data=params, timeout=(30, 900)) if post
                 else s.get(url, params=params, timeout=(30, 900)))
            r.raise_for_status()
            j = r.json()
            if "error" in j:
                raise RuntimeError(j["error"])
            return j
        except Exception as e:  # noqa: BLE001
            wait = min(300, 5 * 2 ** k)
            log.warning("arcgis retry %d/%d (%s); sleep %ds", k + 1, tries, e, wait)
            time.sleep(wait)
    raise RuntimeError(f"arcgis failed: {url}")


def save_json(obj, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_text(json.dumps(obj))
    tmp.rename(dest)


def is_zip(p: Path) -> bool:
    with open(p, "rb") as f:
        return f.read(2) == b"PK"


def is_netcdf(p: Path) -> bool:
    with open(p, "rb") as f:
        return f.read(4) in (b"CDF\x01", b"CDF\x02", b"\x89HDF")


# ----------------------------------------------------------------------------- components
def fetch_fod(s, out: Path, formats, sample: bool):
    d = out / "fpa_fod_7th"
    for f in RDS_AUX[:1] if sample else RDS_AUX:
        download(s, RDS + f, d / f, check=is_zip)
    if sample:
        # one page of the EDW query service: 2024 fires >= 300 acres
        dest = d / "edw_sample_2024_ge300ac.json"
        if not dest.exists():
            j = arcgis(s, EDW, {"where": "fire_year=2024 AND fire_size>=300", "outFields": "*",
                                "returnGeometry": "false", "resultRecordCount": 2000, "f": "json"})
            save_json(j, dest)
            log.info("ok %s (%d records)", dest.name, len(j.get("features", [])))
        return
    for fmt in formats:
        download(s, RDS + RDS_FILES[fmt], d / RDS_FILES[fmt], check=is_zip)


def fetch_gacc(s, out: Path, sample: bool):
    dest = out / "gacc" / ("nifc_gacc_boundaries_simplified.geojson" if sample else "nifc_gacc_boundaries.geojson")
    if dest.exists():
        return dest
    p = {"where": "1=1", "outFields": "*", "outSR": 4326, "f": "geojson"}
    if sample:
        p["maxAllowableOffset"] = 0.01
    r = s.get(GACC, params=p, timeout=(30, 900))
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    tmp.write_bytes(r.content)
    tmp.rename(dest)
    log.info("ok %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
    return dest


def fetch_gridmet(s, out: Path, variables, years, sample: bool):
    d = out / "gridmet"
    if sample:
        v = "erc"
        params = {"var": GRIDMET_NAMES[v], "north": 40, "west": -123, "east": -120, "south": 37,
                  "disableProjSubset": "on", "horizStride": 1, "time_start": "2020-08-15T00:00:00Z",
                  "time_end": "2020-08-17T00:00:00Z", "timeStride": 1, "accept": "netcdf"}
        url = NCSS.format(v=v) + "?" + "&".join(f"{k}={val}" for k, val in params.items())
        download(s, url, d / "ncss_erc_NorCal_20200815_17.nc", check=is_netcdf)
        return
    for y in years:
        for v in variables:
            download(s, GRIDMET.format(v=v, y=y), d / v / f"{v}_{y}.nc", check=is_netcdf)


def _esri_rings(geojson_geom: dict) -> dict:
    from shapely.geometry import shape
    from shapely.geometry.polygon import orient
    from shapely.validation import make_valid

    def polys(g):
        if g.geom_type == "Polygon":
            return [g]
        if g.geom_type in ("MultiPolygon", "GeometryCollection"):
            return [p for x in g.geoms for p in polys(x)]
        return []

    g = make_valid(shape(geojson_geom)).simplify(0.02)
    rings = []
    for p in polys(g):
        p = orient(p, sign=-1.0)
        rings.append([[round(x, 4), round(y, 4)] for x, y in p.exterior.coords])
        rings += [[[round(x, 4), round(y, 4)] for x, y in h.coords] for h in p.interiors]
    return {"rings": rings, "spatialReference": {"wkid": 4326}}


def fetch_summary(s, out: Path):
    """FOD 7th fires per GACC polygon x fire_year x fire_size_class (server-side statistics)."""
    dest = out / "summary" / "fod7_gacc_year_class.csv"
    if dest.exists():
        return
    try:
        import shapely  # noqa: F401
    except ImportError:
        log.error("summary needs shapely; skipping")
        return
    gj = arcgis(s, GACC, {"where": "1=1", "outFields": "GACCAbbreviation", "returnGeometry": "true",
                          "maxAllowableOffset": 0.02, "outSR": 4326, "f": "geojson"})
    stats = json.dumps([{"statisticType": "count", "onStatisticField": "objectid", "outStatisticFieldName": "n"},
                        {"statisticType": "sum", "onStatisticField": "fire_size", "outStatisticFieldName": "acres"}])
    rows = []
    for f in gj["features"]:
        ab = f["properties"]["GACCAbbreviation"]
        geom = json.dumps(_esri_rings(f["geometry"]))
        for y0, y1 in [(1992, 1999), (2000, 2007), (2008, 2015), (2016, 2030)]:
            j = arcgis(s, EDW, {"where": f"fire_year>={y0} AND fire_year<={y1}", "geometry": geom,
                                "geometryType": "esriGeometryPolygon", "spatialRel": "esriSpatialRelIntersects",
                                "inSR": 4326, "groupByFieldsForStatistics": "fire_year,fire_size_class",
                                "outStatistics": stats, "f": "json"}, post=True)
            for x in j["features"]:
                a = x["attributes"]
                rows.append((ab, a["fire_year"], a["fire_size_class"], a["n"], a["acres"]))
        log.info("summary %s done", ab)
    j = arcgis(s, EDW, {"where": "1=1", "groupByFieldsForStatistics": "fire_year,fire_size_class",
                        "outStatistics": stats, "f": "json"})
    for x in j["features"]:
        a = x["attributes"]
        rows.append(("NATIONAL", a["fire_year"], a["fire_size_class"], a["n"], a["acres"]))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "w") as fh:
        fh.write("gacc,fire_year,fire_size_class,n_fires,sum_acres\n")
        for r in sorted(rows):
            fh.write(",".join(str(v) for v in r) + "\n")
    tmp.rename(dest)
    log.info("ok %s (%d rows)", dest.name, len(rows))


def fetch_attributes(s, out: Path):
    meta = s.get(ZENODO_ATTR, timeout=60).json()
    for f in meta["files"]:
        if f["key"].endswith("_FPA_FOD_cons.csv"):
            download(s, f["links"]["self"], out / "fpa_fod_attributes_v1" / f["key"])


def fetch_wfigs(s, out: Path):
    d = out / "wfigs_incident_locations"
    where = "IncidentTypeCategory='WF'"
    n = arcgis(s, WFIGS, {"where": where, "returnCountOnly": "true", "f": "json"})["count"]
    page = 2000
    for off in range(0, n, page):
        dest = d / f"wfigs_wf_{off:07d}.json"
        if dest.exists():
            continue
        j = arcgis(s, WFIGS, {"where": where, "outFields": "*", "returnGeometry": "true", "outSR": 4326,
                              "orderByFields": "OBJECTID", "resultOffset": off, "resultRecordCount": page,
                              "f": "json"})
        save_json(j, dest)
    log.info("wfigs: %d records in %d pages", n, (n + page - 1) // page)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", action="store_true", help="tiny test pull")
    ap.add_argument("--only", default="fod,gacc,gridmet,summary",
                    help="comma list from fod,gacc,gridmet,summary,attributes,wfigs")
    ap.add_argument("--fod-formats", default="sqlite", help="comma list from sqlite,gpkg,gdb,accdb")
    ap.add_argument("--gridmet-vars", default="erc,bi,fm1000,vpd,vs,th",
                    help="from erc,bi,vs,vpd,fm100,fm1000,th,rmin,tmmx,pr")
    ap.add_argument("--years", default="1991-2024", help="gridMET years (one year before 1992 for D-1 lags)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(out / "fetch.log")])
    s = make_session()
    y0, y1 = (int(x) for x in a.years.split("-"))
    comps = ["fod", "gacc", "gridmet", "summary"] if a.sample else [c.strip() for c in a.only.split(",") if c]
    jobs = {"fod": lambda: fetch_fod(s, out, a.fod_formats.split(","), a.sample),
            "gacc": lambda: fetch_gacc(s, out, a.sample),
            "gridmet": lambda: fetch_gridmet(s, out, a.gridmet_vars.split(","), range(y0, y1 + 1), a.sample),
            "summary": lambda: fetch_summary(s, out),
            "attributes": lambda: fetch_attributes(s, out),
            "wfigs": lambda: fetch_wfigs(s, out)}
    failed = []
    for c in comps:
        log.info("=== %s", c)
        try:
            jobs[c]()
        except Exception as e:  # noqa: BLE001
            log.exception("%s failed: %s", c, e)
            failed.append(c)
    manifest = {str(p.relative_to(out)): p.stat().st_size for p in sorted(out.rglob("*"))
                if p.is_file() and not p.name.endswith(".part") and p.name != "MANIFEST.json"}
    (out / "MANIFEST.json").write_text(json.dumps({"created": dt.datetime.now().isoformat(timespec="seconds"),
                                                   "components": comps, "failed": failed,
                                                   "total_bytes": sum(manifest.values()), "files": manifest},
                                                  indent=1))
    log.info("done; %d files, %.1f MB; failed=%s", len(manifest), sum(manifest.values()) / 1e6, failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
