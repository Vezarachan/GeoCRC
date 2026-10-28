"""Event-catalog helpers shared by the earthquake cases: great-circle distance, Gardner-Knopoff declustering, and the
population inside a radius around a point (exposure of a certified shaking circle)."""
from __future__ import annotations
import math
import numpy as np
import pandas as pd


def haversine_km(lon1, lat1, lon2, lat2):
    p = math.pi / 180
    a = 0.5 - np.cos((lat2 - lat1) * p) / 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * (1 - np.cos((lon2 - lon1) * p)) / 2
    return 12742 * np.arcsin(np.sqrt(a))


def gardner_knopoff(cat: pd.DataFrame, t0: str = "2000-01-01") -> pd.DataFrame:
    """Gardner & Knopoff (1974) windows: each event joins the cluster of a larger event within L(M) km and T(M) days
    (before or after); the largest event of a cluster is its mainshock. `cat` needs time (UTC), mag, ev_lon, ev_lat.
    Returns a copy with `cluster` (id of the mainshock) and `mainshock` (bool)."""
    t = ((cat.time - pd.Timestamp(t0, tz="UTC")) / pd.Timedelta(days=1)).to_numpy(float)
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


def pop_profile(raster_path, lon, lat, rmax_km):
    """Population of a raster (e.g. GHS-POP, any projected CRS in metres) by great-circle distance from (lon, lat) up to
    rmax_km. Returns sorted distances of populated cells and the cumulative population, so that
    pop(r) = cum[np.searchsorted(dist, r, side='right')]."""
    import rasterio
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    with rasterio.open(raster_path) as src:
        x0, y0 = Transformer.from_crs(4326, src.crs, always_xy=True).transform(lon, lat)
        h = 1.6 * rmax_km * 1000 + 2000                # generous window for map-scale distortion away from the equator
        w = from_bounds(x0 - h, y0 - h, x0 + h, y0 + h, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=w, boundless=True, fill_value=0.0)
        tr = src.window_transform(w)
        crs = src.crs
    a[~np.isfinite(a) | (a < 0)] = 0.0
    r, c = np.nonzero(a > 0)
    xs, ys = rasterio.transform.xy(tr, r, c)
    lo, la = Transformer.from_crs(crs, 4326, always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    d = haversine_km(lon, lat, np.asarray(lo), np.asarray(la))
    o = np.argsort(d)
    return d[o], np.r_[0.0, np.cumsum(a[r, c][o])]
