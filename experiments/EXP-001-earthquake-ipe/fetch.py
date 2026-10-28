"""EXP-001 data: DYFI 1 km boxes for every CONUS-box earthquake with a DYFI product (replaces the truncated D001).

    python fetch.py list  [--minmag 4.5]          # ComCat catalog of events with DYFI -> catalog.csv
    python fetch.py fetch [--minmag 4.5] [--sample N]   # per-event DYFI 1 km geojson (raw, gzipped) + boxes.parquet
    python fetch.py build [--minmag 4.5]          # one table of boxes with IPE, distances, EPSG 5070 x/y, declustering
    python fetch.py add --event ID [--minmag 4.5] # add one event outside the catalog query (R1 EQ7: the 2024-12-05
                                                  # M7.0 Cape Mendocino mainshock nc75095651 lies at 125.022 W, just
                                                  # outside BBOX), then rerun build

Raw files go to the data root (outside the synced project): $REGIMECRC_DATA or
/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset, under eq_dyfi/. `build` writes the analysis table to
data/processed/ in the project. Resumable: finished events are skipped; failures are recorded in a `skip` file.
No box-count cap and no minimum at fetch time (the old D001 stopped at 250,000 boxes and required >= 300 boxes).
"""
from __future__ import annotations
import argparse, gzip, json, math, os, time
from pathlib import Path
import numpy as np, pandas as pd, requests

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset")) / "eq_dyfi"
COMCAT = "https://earthquake.usgs.gov/fdsnws/event/1/query"
BBOX = dict(minlatitude=24.0, maxlatitude=50.0, minlongitude=-125.0, maxlongitude=-66.0)
PAUSE = 0.5                                   # seconds between requests (be polite to USGS)


def get(url, params=None, retries=5, binary=False):
    for k in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
            if r.status_code == 200:
                time.sleep(PAUSE)
                return r.content if binary else r.text
            if r.status_code in (400, 404):
                return None
        except requests.RequestException:
            pass
        time.sleep(3.0 * (k + 1))
    return None


def ipe_aw07(mag, r_km):
    """Atkinson and Wald (2007) California intensity prediction equation (MMI), epicentral distance, h = 14 km."""
    R = np.sqrt(np.asarray(r_km, float) ** 2 + 14.0 ** 2)
    B = np.maximum(0.0, np.log10(R / 30.0))
    return 12.27 + 2.270 * (mag - 6) + 0.1304 * (mag - 6) ** 2 - 1.30 * np.log10(R) - 0.000707 * R + 1.95 * B - 0.577 * mag * np.log10(R)


def haversine_km(lon1, lat1, lon2, lat2):
    p = math.pi / 180
    a = 0.5 - np.cos((lat2 - lat1) * p) / 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2
    return 12742 * np.arcsin(np.sqrt(a))


def us_land_5070():
    """United States land polygon (Natural Earth 1:50m admin-0, via cartopy) in EPSG 5070."""
    import cartopy.io.shapereader as shpreader
    from shapely.ops import transform, unary_union
    from pyproj import Transformer
    recs = shpreader.Reader(shpreader.natural_earth("50m", "cultural", "admin_0_countries")).records()
    us = unary_union([r.geometry for r in recs if r.attributes.get("ADM0_A3") == "USA"])
    return transform(Transformer.from_crs(4326, 5070, always_xy=True).transform, us)


def cmd_list(minmag, start=2000, end=2024):
    rows = []
    for y in range(start, end + 1):
        txt = get(COMCAT, dict(format="geojson", starttime=f"{y}-01-01", endtime=f"{y + 1}-01-01", minmagnitude=minmag,
                               producttype="dyfi", orderby="time-asc", limit=20000, **BBOX))
        if not txt:
            print(f"{y}: query failed"); continue
        for f in json.loads(txt)["features"]:
            p = f["properties"]; lon, lat, dep = f["geometry"]["coordinates"][:3]
            rows.append(dict(event=f["id"], time=pd.to_datetime(p["time"], unit="ms", utc=True), mag=p["mag"],
                             magtype=p.get("magType"), ev_lon=lon, ev_lat=lat, depth_km=dep, place=p.get("place"),
                             felt=p.get("felt"), cdi_max=p.get("cdi")))
        print(f"{y}: {sum(1 for r in rows if r['time'].year == y)} events", flush=True)
    cat = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    DATA.mkdir(parents=True, exist_ok=True)
    cat.to_csv(DATA / f"catalog_m{minmag}.csv", index=False)
    print(f"{len(cat)} events with DYFI, M >= {minmag} -> {DATA / f'catalog_m{minmag}.csv'}")


def fetch_event(row):
    d = DATA / "events" / row.event; d.mkdir(parents=True, exist_ok=True)
    if (d / "boxes.parquet").exists() or (d / "skip").exists():
        return "cached"
    txt = get(COMCAT, dict(eventid=row.event, format="geojson"))
    if not txt:
        (d / "skip").write_text("event detail failed"); return "skip"
    prod = json.loads(txt)["properties"]["products"]
    dy = prod.get("dyfi", [{}])[0].get("contents", {})
    url = dy.get("dyfi_geo_1km.geojson", {}).get("url")
    if not url:
        (d / "skip").write_text("no dyfi_geo_1km.geojson"); return "skip"
    raw = get(url, binary=True)
    if not raw:
        (d / "skip").write_text("dyfi download failed"); return "skip"
    (d / "dyfi_geo_1km.geojson.gz").write_bytes(gzip.compress(raw))
    rows = []
    for f in json.loads(raw)["features"]:
        pr = f["properties"]; g = f["geometry"]
        c = np.array(g["coordinates"][0]) if g["type"] == "Polygon" else np.array(g["coordinates"][0][0])
        rows.append((float(c[:, 0].mean()), float(c[:, 1].mean()), float(pr.get("cdi", np.nan)), int(pr.get("nresp", 0) or 0)))
    pd.DataFrame(rows, columns=["lon", "lat", "cdi", "nresp"]).to_parquet(d / "boxes.parquet", index=False)
    return f"{len(rows)} boxes"


def cmd_add(event, minmag):
    """Append one event (ComCat detail) to the catalog and fetch its DYFI 1 km boxes."""
    txt = get(COMCAT, dict(eventid=event, format="geojson"))
    f = json.loads(txt); p = f["properties"]; lon, lat, dep = f["geometry"]["coordinates"][:3]
    row = dict(event=f["id"], time=pd.to_datetime(p["time"], unit="ms", utc=True), mag=p["mag"], magtype=p.get("magType"),
               ev_lon=lon, ev_lat=lat, depth_km=dep, place=p.get("place"), felt=p.get("felt"), cdi_max=p.get("cdi"))
    path = DATA / f"catalog_m{minmag}.csv"
    cat = pd.read_csv(path)
    if row["event"] in set(cat.event):
        print(f"{row['event']} already in the catalog")
    else:
        cat = pd.concat([cat, pd.DataFrame([row])], ignore_index=True)
        cat["time"] = pd.to_datetime(cat.time, utc=True, format="ISO8601")
        cat.sort_values("time").to_csv(path, index=False)
        print(f"added {row['event']} M{row['mag']} {row['place']} ({lon:.3f}, {lat:.3f})")
    print(fetch_event(pd.Series(row)))


def cmd_fetch(minmag, sample=None):
    cat = pd.read_csv(DATA / f"catalog_m{minmag}.csv")
    if sample:
        cat = cat.sort_values("mag", ascending=False).head(sample)
    for k, row in enumerate(cat.itertuples()):
        print(f"[{k + 1}/{len(cat)}] {row.event} M{row.mag} {row.place}: {fetch_event(row)}", flush=True)


def gardner_knopoff(cat: pd.DataFrame) -> pd.DataFrame:
    """Gardner & Knopoff (1974) windows: each event joins the cluster of a larger event within L(M) km and T(M) days
    (before or after); the largest event of a cluster is its mainshock. Applied to the DYFI catalog only (approximate)."""
    t = ((cat.time - pd.Timestamp("2000-01-01", tz="UTC")) / pd.Timedelta(days=1)).to_numpy(float)   # unit-safe days
    m = cat.mag.to_numpy(); lon = cat.ev_lon.to_numpy(); lat = cat.ev_lat.to_numpy()
    L = 10 ** (0.1238 * m + 0.983)
    T = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    cluster = np.full(len(cat), -1)
    for i in np.argsort(-m, kind="stable"):
        if cluster[i] >= 0:
            continue
        cluster[i] = i
        near = (cluster < 0) & (np.abs(t - t[i]) <= T[i]) & (haversine_km(lon, lat, lon[i], lat[i]) <= L[i])
        cluster[near] = i
    out = cat.copy()
    out["cluster"] = cat.event.to_numpy()[cluster]
    out["mainshock"] = cluster == np.arange(len(cat))
    return out


def cmd_build(minmag):
    import shapely
    from pyproj import Transformer
    to5070 = Transformer.from_crs(4326, 5070, always_xy=True).transform
    us = us_land_5070(); shapely.prepare(us)
    cat = pd.read_csv(DATA / f"catalog_m{minmag}.csv")
    cat["time"] = pd.to_datetime(cat.time, utc=True, format="ISO8601")
    cat = gardner_knopoff(cat)
    ex, ey = to5070(cat.ev_lon.to_numpy(), cat.ev_lat.to_numpy())
    cat["ev_us_km"] = shapely.distance(us, shapely.points(ex, ey)) / 1000.0      # 0 = epicentre on US land
    frames = []
    for row in cat.itertuples():
        f = DATA / "events" / row.event / "boxes.parquet"
        if f.exists():
            b = pd.read_parquet(f).dropna(subset=["cdi"])
            if len(b):
                frames.append(b.astype({"lon": float, "lat": float, "cdi": float}).assign(event=row.event))
    b = pd.concat(frames, ignore_index=True).merge(
        cat[["event", "time", "mag", "depth_km", "ev_lon", "ev_lat", "place", "ev_us_km", "cluster", "mainshock"]], on="event")
    b["dist_km"] = haversine_km(b.lon.to_numpy(), b.lat.to_numpy(), b.ev_lon.to_numpy(), b.ev_lat.to_numpy())
    b["mmi_ipe"] = ipe_aw07(b.mag.to_numpy(), b.dist_km.to_numpy())
    b["x"], b["y"] = to5070(b.lon.to_numpy(), b.lat.to_numpy())
    b["box_us"] = shapely.contains_xy(us, b.x.to_numpy(), b.y.to_numpy())
    out = ROOT / "data" / "processed" / f"eq_dyfi_boxes_conus_m{minmag}.parquet"
    b.to_parquet(out, index=False)
    s = cat.event.isin(b.event)
    print(f"{b.event.nunique()} events with boxes ({cat[s].mainshock.sum()} mainshocks, {(cat[s].ev_us_km <= 50).sum()} within 50 km of US land), "
          f"{len(b):,} boxes ({(b.nresp >= 3).sum():,} with >= 3 responses) -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "fetch", "build", "add"])
    ap.add_argument("--event", default=None)
    ap.add_argument("--minmag", type=float, default=4.5)
    ap.add_argument("--sample", type=int, default=None, help="fetch only the N largest events")
    a = ap.parse_args()
    {"list": lambda: cmd_list(a.minmag), "fetch": lambda: cmd_fetch(a.minmag, a.sample), "build": lambda: cmd_build(a.minmag),
     "add": lambda: cmd_add(a.event, a.minmag)}[a.cmd]()
