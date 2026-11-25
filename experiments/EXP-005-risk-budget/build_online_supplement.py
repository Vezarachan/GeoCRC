"""Project page and online supplement of the GeoCRC manuscript: a short home page (the animation of standard CRC and GeoCRC,
a summary and maps of the regional results) and a supplement page (Sections O1 to O9) with the
detailed data descriptions and every further result, as interactive Vega-Lite figures and sortable tables with CSV download.

The figures of the v1 supplement are rebuilt panel by panel from the same outputs, with the panels, headings, axes,
scales, marks, line styles, colours and legends of their scripts (fig_regions.py; EXP-003 .../final/fig_flood_supp.py;
EXP-004 figure_redesign/fig_fire_supp.py; EXP-001 figure_redesign/fig_eq_supp.py; EXP-003 x8_basin_miss.py;
fig_short_history.py), plus hover values, cross-panel highlighting and legend toggles. The tables keep the columns of
the v1 tables (supp_tables.py, supp_tables_r6.py, supp_realism_tables.py, power_analysis.py). Content that had only a
table in v1 also gets a chart in the same house style. Nothing is recomputed beyond the aggregations those scripts make.
The text is ported from the v1 supplement (manuscript/versions/v01-IJGIS-draft-2026-10-29/01_supplementary_v1.tex).

    REGIMECRC_DATA=<data root> python build_online_supplement.py
Output: index.html and supplement.html in manuscript/online/ and, the same site for GitHub Pages, in docs/.
The supplement page loads Vega 5.30.0, Vega-Lite 5.21.0 and vega-embed 6.26.0 from jsDelivr; everything else, including the
data each page shows, is inline.
"""
from __future__ import annotations
import datetime as dt
import html
import json
import os
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import LineString, MultiPolygon, Polygon, box, mapping
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP1, EXP3, EXP4 = (ROOT / "experiments" / n for n in ("EXP-001-earthquake-ipe", "EXP-003-flood-lstm", "EXP-004-fpa-fod"))
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
OUT_DIRS = (ROOT / "manuscript" / "online", ROOT / "docs")                     # the same site twice; GitHub Pages serves docs/
BIB = ROOT / "manuscript" / "02_references.bib"
sys.path[:0] = [str(HERE), str(ROOT / "src")]
from supp_tables import FLOOD, FIRE                                          # noqa: E402  region names as in the tables
from online_method_steps import method_steps, problem, stage                 # noqa: E402  data of the animations
from paperfigs.figstyle import (NAT_GREY, PLUG, GEO_BLUE, ALPHA_RED, BAD, REGION_COLS, LATER, HOLD)   # noqa: E402

CDN = "https://cdn.jsdelivr.net/npm/"
LIBS = ("vega@5.30.0/build/vega.min.js", "vega-lite@5.21.0/build/vega-lite.min.js", "vega-embed@6.26.0/build/vega-embed.min.js")
BC = "#8C6D31"                                                               # fig_eq_supp.py: regional bias correction
DIV = ["#2B6CB0", "#EDEDED", "#B2182B"]                                      # figstyle.DIV
PASTEL = ["#CFE0EE", "#F3DDBB", "#D5E8CF", "#E7D4E8", "#F4E3A5", "#D9D9D9"]   # fig_regions.py partition fills
REGC = {"West": REGION_COLS[2], "CEUS": REGION_COLS[0]}                      # eq_common.REGC
NA_ALBERS = "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=20 +lat_2=60 +x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs"
CONUS_ALBERS = "EPSG:5070"
PROJ_NA = {"type": "conicEqualArea", "parallels": [20, 60], "rotate": [96, 0, 0]}
PROJ_US = {"type": "conicEqualArea", "parallels": [29.5, 45.5], "rotate": [96, 0, 0]}
CONUS_BOX = box(-125.5, 24.0, -66.0, 50.0)
# rule styles of the v1 figures (figstyle.RULE_MARK; line widths scaled from points to screen pixels)
STY = {"national": dict(c=NAT_GREY, shape="square", fill=NAT_GREY, w=1.6), "plugin": dict(c=PLUG, shape="triangle-up", fill="#ffffff", w=1.6),
       "geo": dict(c=GEO_BLUE, shape="circle", fill=GEO_BLUE, w=2.1), "bias": dict(c=BC, shape="diamond", fill="#ffffff", w=1.6)}
LAB = {"flood": {"national": "Standard CRC (one λ for all regions)", "plugin": "Regional plug-in (no CRC correction)", "geo": "GeoCRC (one λ per region)"},
       "wildfire": {"national": "Standard CRC (one cut-off for all areas)", "plugin": "Regional plug-in (no CRC correction)",
                    "geo": "GeoCRC (one cut-off per area)"},
       "earthquake": {"national": "Standard CRC (one margin for both regions)", "plugin": "Regional plug-in (no CRC correction)",
                      "bias": "Regional bias correction + standard CRC", "geo": "GeoCRC (one margin per region)"}}
KEY = {"Global CRC": "national", "Regional plug-in": "plugin", "RegimeCRC": "geo", "Regional bias correction + Global CRC": "bias"}
SHORT = {"national": "Standard CRC", "plugin": "Regional plug-in", "geo": "GeoCRC", "bias": "Bias correction + standard CRC"}
CASES = {"flood": dict(title="Flood alerts", exp=EXP3, alpha=0.3, names=FLOOD, word="regions", cf="{:.1f}"),
         "wildfire": dict(title="Wildfire flags", exp=EXP4, alpha=0.25, names=FIRE, word="areas", cf="{:.2f}"),
         "earthquake": dict(title="Earthquake intensity", exp=EXP1, alpha=0.1, names={"West": "West", "CEUS": "CEUS"}, word="regions", cf="{:.2f}")}


# ----------------------------------------------------------------------------------------------------------- helpers
def r(x, k=8):
    """Float for the inline data, rounded far below any printed digit (tables format from it); NaN becomes null."""
    return None if x is None or not np.isfinite(float(x)) else round(float(x), k)


def p_fmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def share(v):
    return "0" if v == 0 else f"{v:.2f}"


def C(d, v=None, b=False):
    """Table cell: display string, sort value, bold."""
    out = {"d": d, "v": d if v is None else (r(v, 6) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, np.integer) else v))}
    if b:
        out["b"] = 1
    return out


def records(df):
    """DataFrame rows as dicts with NaN as null (JSON has no NaN)."""
    return df.astype(object).where(pd.notna(df), None).to_dict("records")


def rounded(o, k=3):
    if isinstance(o, float):
        return round(o, k)
    if isinstance(o, (list, tuple)):
        return [rounded(x, k) for x in o]
    if isinstance(o, dict):
        return {a: rounded(b, k) for a, b in o.items()}
    return o


def to_ll(x, y, crs):
    p = gpd.GeoSeries(gpd.points_from_xy([x], [y]), crs=crs).to_crs(4326).iloc[0]
    return round(p.x, 3), round(p.y, 3)


def features(gdf, proj, tol, min_km2, props, fid=None, holes=True):
    """Simplify in a metric CRS, drop small islands (and, with holes=False, the holes), return GeoJSON features in lon/lat
    (~100 m) with clockwise exterior rings, the d3 / Vega convention for spherical polygons."""
    g = gdf.to_crs(proj).copy()
    if not holes:
        g["geometry"] = [unary_union([Polygon(p.exterior) for p in (gm.geoms if isinstance(gm, MultiPolygon) else [gm])]) for gm in g.geometry]
    g["geometry"] = g.geometry.simplify(tol, preserve_topology=True).buffer(0)
    keep = []
    for gm in g.geometry:
        parts = [p for p in (gm.geoms if isinstance(gm, MultiPolygon) else [gm]) if isinstance(p, Polygon) and p.area >= min_km2 * 1e6]
        keep.append(MultiPolygon(parts) if len(parts) > 1 else parts[0])
    g["geometry"] = keep
    g = g.to_crs(4326)
    out = []
    for _, row in g.iterrows():
        gm = row.geometry
        parts = [orient(p, sign=-1.0) for p in (gm.geoms if isinstance(gm, MultiPolygon) else [gm])]
        f = {"type": "Feature", "properties": {k: (v.item() if hasattr(v, "item") else v) for k, v in ((k, row[k]) for k in props)},
             "geometry": rounded(mapping(MultiPolygon(parts) if len(parts) > 1 else parts[0]))}
        if fid:
            f["id"] = str(row[fid])
        f.update({k: f["properties"][k] for k in ("name", "fill") if k in f["properties"]})     # top level for selections
        out.append(f)
    return out


def colour_partition(gdf):
    """fig_regions.py: greedy graph colouring, regions that touch get different pastel fills."""
    geoms = gdf.geometry.buffer(2000).values
    cols = []
    for i, g in enumerate(geoms):
        used = {cols[j] for j in range(i) if g.intersects(geoms[j])}
        cols.append(next(c for c in PASTEL if c not in used))
    return cols


def scalebar(bounds, fx, fy, km, crs):
    """fig_regions.scalebar: a bar of `km` at axes fraction (fx, fy) of the projected bounds, as lon/lat end points."""
    x0, y0, x1, y1 = bounds
    bx, by = x0 + fx * (x1 - x0), y0 + fy * (y1 - y0)
    a, b = to_ll(bx, by, crs), to_ll(bx + km * 1000, by, crs)
    t = to_ll(bx + km * 500, by + 0.035 * (y1 - y0), crs)
    return dict(lon=a[0], lat=a[1], lon2=b[0], lat2=b[1], tlon=t[0], tlat=t[1], text=f"{km:,} km")


# ------------------------------------------------------------------------------------------- figure data (v1 scripts)
def regions_map():
    """Figure S1 of v1 (fig_regions.py): flood regions with gauges, GACCs with large fires, NSHM regions with events."""
    d = {}
    hyb = pd.concat([gpd.read_file(DATA / "caravan" / "hydrobasins" / f"hybas_{x}_lev03_v1c.shp") for x in ("na", "ar")])
    hyb["HYBAS_ID"] = hyb.HYBAS_ID.astype(str)
    hyb = gpd.GeoDataFrame(hyb, crs="EPSG:4326").to_crs(NA_ALBERS)
    hyb["geometry"] = hyb.geometry.simplify(2500)
    study = hyb[hyb.HYBAS_ID.isin(FLOOD)].copy()
    other = hyb[~hyb.HYBAS_ID.isin(FLOOD)]
    gauges = pd.read_csv(EXP3 / "fl8_q2pred_basins.csv", dtype={"region": str}).region.value_counts()
    study["gauges"] = study.HYBAS_ID.map(gauges).astype(int)
    study["rp"] = study.geometry.representative_point()
    study["rp_x"] = [p.x for p in study.rp]
    study = study.sort_values("rp_x").reset_index(drop=True)                 # numbered west to east
    study["no"] = np.arange(1, len(study) + 1)
    study["fill"] = colour_partition(study)
    study["name"] = study.HYBAS_ID.map(FLOOD)
    study["area"] = study.SUB_AREA.round(0)
    x0, y0, x1, y1 = study.total_bounds
    pad = 0.04 * (x1 - x0)
    frame = box(x0 - 2 * pad, y0 - 2 * pad, x1 + 2 * pad, y1 + 2 * pad)
    land = gpd.GeoDataFrame(geometry=[unary_union(other.clip(frame).geometry)], crs=NA_ALBERS)
    land["k"] = "land"
    d["geo_flood"] = features(study, NA_ALBERS, 5000, 300, ["no", "name", "HYBAS_ID", "area", "gauges", "fill"], "HYBAS_ID")
    d["geo_flood_land"] = features(land, NA_ALBERS, 12000, 1500, ["k"])
    d["hgeo_flood"] = features(study, NA_ALBERS, 15000, 2000, ["name"], "HYBAS_ID", holes=False)   # coarser, for the small home-page map
    d["hgeo_flood_land"] = features(land, NA_ALBERS, 30000, 30000, ["k"], holes=False)
    d["lab_flood"] = [dict(no=int(n), name=nm, lon=a, lat=b) for n, nm, (a, b) in
                      zip(study.no, study.name, (to_ll(p.x, p.y, NA_ALBERS) for p in study.rp))]
    d["sb_flood"] = [scalebar((x0 - pad, y0 - pad, x1 + pad, y1 + pad), 0.06, 0.04, 1000, NA_ALBERS)]
    bas = pd.read_csv(DATA / "caravan" / "basins.csv", dtype={"region": str})
    bas = bas[bas.region.isin(FLOOD)]
    assert len(bas) == 1207
    d["gauges"] = [dict(lon=round(a, 3), lat=round(b, 3), name=FLOOD[g]) for a, b, g in zip(bas.gauge_lon, bas.gauge_lat, bas.region)]
    gacc = gpd.read_file(EXP4 / "sample" / "gacc" / "nifc_gacc_boundaries_simplified.geojson")
    gacc = gacc[gacc.GACCAbbreviation != "AICC"].copy()
    gacc["geometry"] = gacc.geometry.make_valid().intersection(CONUS_BOX)
    gacc = gacc.to_crs(CONUS_ALBERS)
    gacc["geometry"] = gacc.geometry.simplify(2000)
    u4 = pd.read_csv(EXP4 / "units.csv")
    u4 = u4[(u4.scheme == "RegimeCRC (GACC)") & (u4.alpha == 0.25) & (u4.FIRE_YEAR >= 2015)]
    large = u4.groupby("gacc").n_large.sum()
    assert large.sum() == 21199
    gacc["large"] = gacc.GACCAbbreviation.map(large).astype(int)
    gacc = gacc.reset_index(drop=True)
    gacc["fill"] = colour_partition(gacc)
    gacc["name"] = gacc.GACCAbbreviation.map(FIRE)
    short = {"ONCC": "N. California", "OSCC": "S. California", "NWCC": "Northwest", "NRCC": "N. Rockies", "GBCC": "Great Basin",
             "SWCC": "Southwest", "RMCC": "Rocky Mountain", "EACC": "Eastern Area", "SACC": "Southern Area"}
    d["geo_wildfire"] = features(gacc, CONUS_ALBERS, 3000, 200, ["GACCAbbreviation", "name", "large", "fill"], "GACCAbbreviation")
    offshore = {"ONCC": (-560e3, 40e3), "OSCC": (-520e3, -170e3)}            # labels outside the narrow California areas
    labs = []
    for _, row in gacc.iterrows():
        p = row.geometry.representative_point()
        dx, dy = offshore.get(row.GACCAbbreviation, (0, 0))
        a, t = to_ll(p.x, p.y, CONUS_ALBERS), to_ll(p.x + dx, p.y + dy, CONUS_ALBERS)
        labs.append(dict(name=row["name"], short=short[row.GACCAbbreviation], large=int(row.large), lon=a[0], lat=a[1], tlon=t[0], tlat=t[1],
                         leader=row.GACCAbbreviation in offshore))
    d["lab_wildfire"] = labs
    gx0, gy0, gx1, gy1 = gacc.total_bounds
    xlim = (gx0 - 0.11 * (gx1 - gx0), gx1 + 0.01 * (gx1 - gx0))
    d["sb_wildfire"] = [scalebar((xlim[0], gy0, xlim[1], gy1), 0.02, 0.06, 500, CONUS_ALBERS)]
    sys.path.insert(0, str(EXP1))
    import run as EQ                                                         # EXP-001: events and NSHM polygon
    boxes = EQ.load()
    ev = boxes.groupby("event").agg(lon=("ev_lon", "first"), lat=("ev_lat", "first"), mag=("mag", "first"), time=("time", "first"),
                                    place=("place", "first")).reset_index()
    ev["region"] = EQ.west_ceus(ev.lon.to_numpy(), ev.lat.to_numpy())
    u1 = pd.read_csv(EXP1 / "units.csv")
    deferred = set(u1[(u1.scheme == "RegimeCRC (NSHM)") & u1.lam.isna()].event)
    scored = set(u1.event)
    ev["kind"] = np.where(ev.event.isin(deferred), "deferred", np.where(ev.event.isin(scored), "scored", "calibration only"))
    assert len(ev) == 138 and (ev.kind == "deferred").sum() == 4
    conus = gpd.GeoDataFrame(geometry=[gacc.to_crs("EPSG:4326").union_all()], crs="EPSG:4326")
    west_poly = gpd.GeoDataFrame(geometry=[EQ.wus_polygon("2018")], crs="EPSG:4326")
    west = conus.overlay(west_poly, how="intersection")
    ceus = conus.overlay(west_poly, how="difference")
    nshm = pd.concat([west.assign(name="West", fill=PASTEL[1]), ceus.assign(name="CEUS", fill=PASTEL[0])], ignore_index=True)
    d["geo_nshm"] = features(gpd.GeoDataFrame(nshm, crs="EPSG:4326"), CONUS_ALBERS, 3000, 200, ["name", "fill"])
    line = gpd.read_file(DATA / "eq_dyfi" / "aux" / "nshm2014-2018_wus-ceus-boundary.geojson").to_crs(4326)
    d["geo_nshm_line"] = [{"type": "Feature", "properties": {}, "geometry": rounded(mapping(gm))} for gm in line.geometry]
    ev["date"] = pd.to_datetime(ev.time, utc=True).dt.strftime("%Y-%m-%d")
    ev = ev.sort_values("kind")
    d["events"] = [dict(lon=round(x.lon, 3), lat=round(x.lat, 3), mag=round(x.mag, 2), sz=round((2.0 + (x.mag - 4.5) * 9.0) * 3.2, 1),
                        date=x.date, place=x.place, region=x.region, kind=x.kind) for x in ev.itertuples()]
    n = ev.groupby("region").size()
    pts = ev.set_index("place")
    p_min = pts[pts.index.str.contains("Mineral", na=False)].iloc[0]
    p_paw = pts[pts.index.str.contains("Pawnee", na=False)].iloc[0]
    def offset(lon, lat, dx, dy):
        q = gpd.GeoSeries(gpd.points_from_xy([lon], [lat]), crs=4326).to_crs(CONUS_ALBERS).iloc[0]
        return to_ll(q.x + dx, q.y + dy, CONUS_ALBERS)
    wl, cl = to_ll(-1.95e6, 0.42e6, CONUS_ALBERS), to_ll(0.55e6, 2.45e6, CONUS_ALBERS)
    wa = to_ll(-1.45e6, 1.05e6, CONUS_ALBERS)
    d["lab_quake"] = [dict(text=f"West|{n['West']} events", lon=wl[0], lat=wl[1], bold=True, alon=wa[0], alat=wa[1]),
                      dict(text=f"CEUS|{n['CEUS']} events", lon=cl[0], lat=cl[1], bold=True, alon=None, alat=None)]
    for p, txt, (dx, dy) in ((p_min, "Mineral 2011|(deferred)", (330e3, -330e3)), (p_paw, "Pawnee 2016", (-260e3, 450e3))):
        t = offset(p.lon, p.lat, dx, dy)
        d["lab_quake"].append(dict(text=txt, lon=t[0], lat=t[1], bold=False, alon=round(p.lon, 3), alat=round(p.lat, 3)))
    d["sb_quake"] = [scalebar((xlim[0], gy0, xlim[1], gy1), 0.02, 0.88, 500, CONUS_ALBERS)]
    return d, study[["no", "name", "HYBAS_ID"]]


def tolerance_data():
    """Figures S2 to S4 of v1: the series of fig_flood_supp.py, fig_fire_supp.py and fig_eq_supp.py, with their aggregations."""
    d = {}
    # flood (fig_flood_supp.py): pooled = mean of the regional mean losses; days = mean of the regional costs
    sw = pd.read_csv(EXP3 / "alpha_sweep.csv", dtype={"audit": str})
    sw = sw[sw.scheme.isin(["Global CRC", "Regional plug-in", "RegimeCRC"]) & (sw.alpha >= 0.1)]
    d["f_tol_flood"] = [dict(series=LAB["flood"][KEY[s]], key=KEY[s], alpha=round(a, 2), pooled=r(g.mean_loss.mean()), cost=r(g.cost.mean(), 3),
                             nholm=int((g.p_t_holm < 0.05).sum())) for (s, a), g in sw.groupby(["scheme", "alpha"])]
    u = pd.read_csv(EXP3 / "units.csv", dtype={"region": str})
    show = {"7030049270": REGION_COLS[0], "7030047060": REGION_COLS[1], "7030073620": REGION_COLS[2]}
    g = u[(u.scheme == "RegimeCRC (HydroBASINS)") & (u.alpha == 0.3) & (u.wy >= 2007)]
    rows = [dict(name=FLOOD[a], year=int(b), v=r(c), series=LAB["flood"]["geo"], col=show.get(a), named=a in show) for a, b, c in zip(g.region, g.wy, g.m)]
    gl = u[(u.scheme == "Global CRC") & (u.alpha == 0.3) & (u.wy >= 2007)].groupby("wy").m.first()
    rows += [dict(name="standard CRC", year=int(a), v=r(b), series=LAB["flood"]["national"], col=None, named=False) for a, b in gl.items()]
    d["f_set_flood"] = rows
    labs = []
    for a, col in show.items():
        last = g[g.region == a].sort_values("wy").m.iloc[-1]
        below = FLOOD[a].startswith("Mississippi")
        labs.append(dict(text=FLOOD[a], x=2017.9, y=r(last + (-0.02 if below else 0.02)), below=below, col="#222222"))
    labs.append(dict(text="standard CRC", x=2017.9, y=r(gl.iloc[-1] + 0.02), below=False, col="#555555"))
    d["f_setlab_flood"] = labs
    # wildfire (fig_fire_supp.py, fire_common.sweep): pooled = mean of regional means; cost = pooled share of small fires
    s = pd.read_csv(EXP4 / "alpha_sweep.csv")
    s = s[(s.audit != "ALL") & s.scheme.isin(["Global CRC", "Regional plug-in", "RegimeCRC"]) & (s.alpha >= 0.1)]
    d["f_tol_wildfire"] = [dict(series=LAB["wildfire"][KEY[k]], key=KEY[k], alpha=round(a, 2), pooled=r(g.mean_loss.mean()),
                                cost=r(g.small_flagged.sum() / g.small_fires.sum()), nholm=int((g.p_t_holm < 0.05).sum()))
                           for (k, a), g in s.groupby(["scheme", "alpha"])]
    u = pd.read_csv(EXP4 / "units.csv")
    u = u[np.isclose(u.alpha, 0.25) & (u.FIRE_YEAR >= 2015)]
    pg = u[(u.scheme == "RegimeCRC (GACC)") & (u.audit == u.gacc)]
    ex_year = int(pd.read_csv(EXP4 / "figure_redesign" / "fig_extract_example.csv").year.iloc[0])
    order = pg[pg.FIRE_YEAR == ex_year].set_index("gacc").lam.rsub(1).sort_values().index
    show = dict(zip((order[0], order[len(order) // 2], order[-1]), REGION_COLS))
    rows = [dict(name=FIRE[a], year=int(b), v=r(1 - c, 5), series=LAB["wildfire"]["geo"], col=show.get(a), named=a in show)
            for a, b, c in zip(pg.gacc, pg.FIRE_YEAR, pg.lam)]
    nat = u[u.scheme == "Global CRC"].groupby("FIRE_YEAR").lam.first().rsub(1)
    rows += [dict(name="standard CRC", year=int(a), v=r(b, 5), series=LAB["wildfire"]["national"], col=None, named=False) for a, b in nat.items()]
    d["f_set_wildfire"] = rows
    labs = []
    for a in show:
        gg = pg[pg.gacc == a].sort_values("FIRE_YEAR")
        below = FIRE[a] != "Rocky Mountain"
        y = (1 - gg.lam.iloc[-5:]).min() * 0.93 if below else (1 - gg.lam.iloc[-1]) * 1.06
        labs.append(dict(text=FIRE[a], x=2023.9, y=r(y, 5), below=below, col="#222222"))
    d["f_setlab_wildfire"] = labs
    # earthquake (fig_eq_supp.py): per region and rule, all tolerances
    sw = pd.read_csv(EXP1 / "alpha_sweep.csv")
    sw = sw[sw.scheme.isin(KEY)]
    d["f_tol_earthquake"] = [dict(series=LAB["earthquake"][KEY[x.scheme]], key=KEY[x.scheme], region=x.audit, alpha=round(x.alpha, 2),
                                  loss=r(x.mean_loss), p=r(x.p_t_holm), sig=bool(x.p_t_holm < 0.05), area=r(x.area6_mean_km2 / 1e3, 4))
                             for x in sw.itertuples()]
    u = pd.read_csv(EXP1 / "units.csv")
    u = u[np.isclose(u.alpha.fillna(-1), 0.1)]
    u["date"] = pd.to_datetime(u.time, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    g = u[u.scheme == "RegimeCRC (NSHM)"].sort_values("date")
    nat = u[u.scheme == "Global CRC"].sort_values("date")
    rows = [dict(series=LAB["earthquake"]["geo"], region=x.region, date=x.date, v=r(x.lam, 3), place=x.place, mag=r(x.mag, 2), npast=int(x.n_past),
                 deferred=bool(np.isnan(x.lam))) for x in g.itertuples()]
    rows += [dict(series=LAB["earthquake"]["national"], region="both", date=x.date, v=r(x.lam, 3), place=x.place, mag=r(x.mag, 2), npast=None,
                  deferred=False) for x in nat.itertuples()]
    d["f_set_earthquake"] = rows
    labs = []
    for reg, up in (("West", False), ("CEUS", True)):
        ok = g[(g.region == reg) & g.lam.notna()]
        labs.append(dict(text=reg, date=ok.date.iloc[-1], y=r(ok.lam.iloc[-1] + (0.2 if up else -0.2), 3), below=not up, col="#222222", bold=True))
    labs.append(dict(text="standard CRC", date=nat.date.iloc[-1], y=r(nat.lam.iloc[-1] + 0.2, 3), below=False, col=NAT_GREY, bold=False))
    nd = g[g.lam.isna()]
    labs.append(dict(text="CEUS deferred", date=(pd.Timestamp(nd.date.max()) + pd.Timedelta(days=330)).strftime("%Y-%m-%d"), y=0.25, below=None,
                     col=HOLD, bold=False))
    d["f_setlab_earthquake"] = labs
    return d


def basin_data():
    """Figure S5 of v1 (x8_basin_miss.py): basins sized by floods (capped at 40), coloured by the share not warned."""
    P = pd.read_csv(EXP3 / "x8_basin_miss.csv", dtype={"region": str}).sort_values("floods")
    return [dict(gauge=x.gauge_id, name=FLOOD[x.region], floods=int(x.floods), fc=int(min(x.floods, 40)), miss=r(x.miss),
                 lon=r(x.gauge_lon, 3), lat=r(x.gauge_lat, 3)) for x in P.itertuples()]


def short_history_data():
    """Figure S6 of v1 (fig_short_history.py)."""
    X = pd.read_csv(EXP3 / "x6_short_history.csv", dtype={"k": str})
    E = pd.read_csv(EXP1 / "units.csv")
    c = E[(E.scheme == "RegimeCRC (NSHM)") & (E.region == "CEUS") & np.isclose(E.alpha, 0.1)].sort_values("n_past")
    c["date"] = pd.to_datetime(c.time, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    long = [dict(k=x.k, i=i, series=s, v=r(v)) for i, x in enumerate(X.itertuples())
            for s, v in (("effective target", x.eff_target_mean), ("worst region", x.worst), ("pooled", x.pooled))]
    days = [dict(k=x.k, i=i, v=r(x.alert_days, 2), flat=i >= len(X) - 2) for i, x in enumerate(X.itertuples())]
    n = c.n_past.to_numpy()
    dfr = c.lam.isna().to_numpy()
    ceus = [dict(npast=int(x.n_past), date=x.date, place=x.place, loss=r(x.loss), lam=r(x.lam, 3), eff=r(max(x.eff_target, 0)),
                 deferred=bool(np.isnan(x.lam))) for x in c.itertuples()]
    hatch = [dict(a=float(n.min() - 0.5), b=float(n[dfr].max() + 0.5))]
    return dict(f_sh_flood=long, f_sh_days=days, f_sh_ceus=ceus, f_sh_hatch=hatch), (float(n.min() - 0.5), float(n.max() + 0.5))


# ------------------------------------------------------------------------------------------------ table-only content
def sweep():
    """Per region, tolerance and rule (rows), and per tolerance and rule (summary, as tab:tolerance-sweep)."""
    rows, summ = [], []
    for case, c in CASES.items():
        S = pd.read_csv(c["exp"] / "alpha_sweep.csv", dtype={"audit": str})
        S = S[S.scheme.isin(KEY) & (S.audit != "ALL")]
        for x in S.itertuples():
            rows.append(dict(case=case, region=x.audit, name=c["names"].get(x.audit, x.audit), alpha=round(x.alpha, 2),
                             rule=SHORT[KEY[x.scheme]], loss=r(x.mean_loss), lo=r(x.ci_lo), hi=r(x.ci_hi), p=r(x.p_t_holm),
                             fail=bool(x.p_t_holm < 0.05), units=int(x.units)))
        for (a, sch), d in S.groupby(["alpha", "scheme"]):
            ok = np.isfinite(d.cost.to_numpy(float))                         # regions with every unit deferred have no cost
            w = d.units
            summ.append(dict(case=case, alpha=round(a, 2), rule=SHORT[KEY[sch]], above=int((d.mean_loss > a).sum()),
                             fail=int((d.p_t_holm < 0.05).sum()), cost=float(np.average(d.cost[ok], weights=d.units[ok])),
                             deferred=float(np.average(d.share_deferred, weights=w)), noninf=float(np.average(d.share_non_informative, weights=w))))
    return pd.DataFrame(rows), pd.DataFrame(summ)


def frontier():
    F = pd.read_csv(HERE / "frontier_R1.csv")
    cases = {"Flood alerts (LSTM)": ("flood", "Persistence + RegimeCRC", "persistence forecast with GeoCRC"),
             "Wildfire (XGBoost)": ("wildfire", None, None),
             "Earthquake (IPE)": ("earthquake", "Regional bias correction + Global CRC", "regional bias correction with standard CRC")}
    rows = []
    for k, (case, other, desc) in cases.items():
        for _, x in F[F.case == k].iterrows():
            for col, rule in (("Global CRC", "Standard CRC"), ("RegimeCRC", "GeoCRC"), ("Regional plug-in", "Regional plug-in"), (other, "Other rule")):
                if col and np.isfinite(x[col]):
                    rows.append(dict(case=case, worst=round(x.worst_level, 2), rule=rule, cost=r(x[col], 5), note=desc if rule == "Other rule" else rule))
    return pd.DataFrame(rows)


def realism():
    T = pd.read_csv(EXP4 / "realism_table.csv")
    X = pd.read_csv(EXP4 / "x10_recalibration_table.csv")
    T = pd.concat([T, X[X.rule.str.startswith("recalibrated")]], ignore_index=True).set_index("rule")
    spec = [("Fire-danger rule: ERC at or above a percentile of the area's ERC", "ERC", f"{q}th percentile", f"ERC >= GACC {q}th percentile (NFDRS-style)")
            for q in (80, 90, 95, 97)]
    spec += [("ERC as the score", "ERC score", "Standard CRC", "ERC + one national CRC"), ("ERC as the score", "ERC score", "GeoCRC", "ERC + GeoCRC"),
             ("XGBoost (main model)", "XGBoost", "Cut-off 0.5", "XGBoost, uncalibrated default (0.5)"),
             ("XGBoost (main model)", "XGBoost", "Standard CRC", "XGBoost + one national CRC"),
             ("XGBoost (main model)", "XGBoost", "GeoCRC", "XGBoost + GeoCRC"),
             ("XGBoost recalibrated per GACC", "Recalibrated", "Cut-off 0.5", "recalibrated per GACC, default 0.5"),
             ("XGBoost recalibrated per GACC", "Recalibrated", "Standard CRC", "recalibrated per GACC + standard CRC"),
             ("XGBoost recalibrated per GACC", "Recalibrated", "GeoCRC", "recalibrated per GACC + GeoCRC")]
    wf = [dict(pred=p, row=f"{s} · {ru}", rule=ru, pooled=r(T.loc[k].pooled_risk), above=int(T.loc[k].above_point), fail=int(T.loc[k].above_holm),
               worstname=FIRE[T.loc[k].worst_region], worst=r(T.loc[k].worst_risk), spread=r(T.loc[k].sd_between), pperm=r(T.loc[k].p_perm),
               small=r(T.loc[k].small_flagged_share), peryear=r(T.loc[k].small_flagged_per_year, 1), noninf=r(T.loc[k].share_non_informative))
          for p, s, ru, k in spec]
    T = pd.read_csv(EXP3 / "realism_table.csv").set_index("rule")
    fl = []
    for head, short, k in (("Model's own 2-year flow (main rule)", "Model 2-year", "model's 2-year flow (GloFAS-style)"),
                           ("Model's own 5-year flow", "Model 5-year", "model's 5-year flow"),
                           ("Observed 2-year flow, a fixed level per gauge", "Observed 2-year", "observed 2-year flow (stage-style)")):
        for ru, key in (("No calibration (λ = 1)", f"{k}, uncalibrated (m = 1)"), ("Standard CRC", f"{k} + one national CRC"), ("GeoCRC", f"{k} + GeoCRC")):
            x = T.loc[key]
            fl.append(dict(pred=head, row=f"{short} · {ru.split(' (')[0]}", rule=ru, pooled=r(x.pooled_risk), above=int(x.above_point),
                           fail=int(x.above_holm), worst=r(x.worst_risk), spread=r(x.sd_between), pperm=r(x.p_perm), days=r(x.alert_days, 2),
                           noninf=r(x.share_non_informative)))
    T = pd.read_csv(EXP1 / "realism_table.csv")
    pname = {"California IPE (transferred as is)": ("California IPE, transferred as is", "California IPE"),
             "Regional bias correction (E-R2)": ("Regional bias correction", "Bias correction"),
             "Regionally refitted IPE (E-R1)": ("Regionally refitted IPE", "Refitted IPE")}
    rname = {"margin 0": "Margin 0", "one national CRC": "Standard CRC", "GeoCRC": "GeoCRC"}
    eq = []
    for (pk, ru), dd in T.groupby(["predictor", "rule"], sort=False):
        dd = dd.set_index("region")
        w, c = dd.loc["West"], dd.loc["CEUS"]
        eq.append(dict(pred=pname[pk][0], row=f"{pname[pk][1]} · {rname[ru]}", rule=rname[ru], west=r(w.risk), ceus=r(c.risk), deferred=int(c.deferred),
                       spread=r(w.sd_between), pperm=r(w.p_perm), viw=r(w.miss_vi_event_mean), vic=r(c.miss_vi_event_mean), people=r(c.pop_vi_median, 0)))
    return wf, fl, eq


# ------------------------------------------------------------------------------------------------------ references
def parse_bib(keys):
    s = BIB.read_text()
    out = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", s):
        key = m.group(2)
        if key not in keys:
            continue
        i = j = m.end()
        depth = 1
        while depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        body, f, k = s[i:j - 1], {}, 0
        while True:
            fm = re.compile(r"\s*(\w+)\s*=\s*").search(body, k)
            if not fm:
                break
            k = fm.end()
            if body[k] == "{":
                depth, e = 1, k + 1
                while depth:
                    depth += {"{": 1, "}": -1}.get(body[e], 0)
                    e += 1
                f[fm.group(1).lower()], k = body[k + 1:e - 1], e
            else:
                e = body.find(",", k)
                e = len(body) if e < 0 else e
                f[fm.group(1).lower()], k = body[k:e].strip().strip('"'), e
        out[key] = (m.group(1).lower(), f)
    assert set(out) == set(keys), set(keys) - set(out)
    return out


def detex(t):
    for a, b in ((r"{\~n}", "ñ"), (r"{\'i}", "í"), (r"{\'e}", "é"), (r'{\"u}', "ü"), (r"{\c{c}}", "ç"), (r"\&", "&"), (r"\_", "_"),
                 ("``", "“"), ("''", "”"), ("--", "–")):
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t.replace("{", "").replace("}", "")).strip()


def authors(f):
    return [detex(a.strip()) for a in re.split(r"\s+and\s+", f.get("author", ""))]


def last(a):
    return a.split(",")[0].strip()


def cite_short(entry):
    a, y = authors(entry[1]), entry[1].get("year", "n.d.")
    if len(a) == 1:
        return last(a[0]), y
    if len(a) == 2 and a[1] != "others":
        return f"{last(a[0])} and {last(a[1])}", y
    return f"{last(a[0])} et al.", y


def ref_line(entry):
    typ, f = entry
    a = authors(f)

    def init(n):
        if "," not in n:
            return n
        ln, fn = [x.strip() for x in n.split(",", 1)]
        return ln + ", " + " ".join(p if p.endswith(".") else "-".join(q[0] + "." for q in p.split("-")) for p in re.split(r"\s+", fn) if p)
    shown = [init(x) for x in a if x != "others"]
    au = ", ".join(shown[:3]) + (", et al." if len(a) > 3 or "others" in a else "")
    venue = f.get("journal") or f.get("booktitle") or f.get("howpublished") or ""
    if typ == "techreport":
        venue = ", ".join(x for x in (f.get("institution"), " ".join(filter(None, (f.get("type"), f.get("number"))))) if x)
    extra = ", ".join(x for x in (f.get("volume"), f.get("pages")) if x)
    txt = f"{html.escape(au)} ({f.get('year', 'n.d.')}). {html.escape(detex(f.get('title', '')))}. <i>{html.escape(detex(venue))}</i>"
    txt += (f", {html.escape(detex(extra))}" if extra else "") + "."
    if f.get("doi"):
        txt += f' <a href="https://doi.org/{html.escape(f["doi"])}">doi:{html.escape(f["doi"])}</a>'
    return txt


def add_citations(text, bib):
    def rep(m):
        keys = [k.strip() for k in m.group(2).split(",")]
        parts = [cite_short(bib[k]) for k in keys]
        if m.group(1) == "citet":
            return "; ".join(f'<a href="#ref-{k}">{a} ({y})</a>' for k, (a, y) in zip(keys, parts))
        return "(" + "; ".join(f'<a href="#ref-{k}">{a} {y}</a>' for k, (a, y) in zip(keys, parts)) + ")"
    return re.sub(r"\{(citep|citet):([^}]+)\}", rep, text)


# ---------------------------------------------------------------------------------------------------- spec helpers
def all_ticks(o):
    """Vega thins explicit tick values down to tickCount; keep every listed tick, as in the v1 figures."""
    if isinstance(o, dict):
        ax = o.get("axis")
        if isinstance(ax, dict) and isinstance(ax.get("values"), list):
            ax["tickCount"] = len(ax["values"])
        for v in o.values():
            all_ticks(v)
    elif isinstance(o, list):
        for v in o:
            all_ticks(v)


def unit(height, layers, **kw):
    return {"width": "container", "height": height, "layer": layers, **kw}


TIPS = {"pooled": "mean loss", "nholm": "significant", "cost": "cost", "loss": "loss", "area": "area (1,000 km²)"}
SERIES_PARAMS = [{"name": "off", "value": []}, {"name": "hl", "value": ""}]
OFF = {"filter": "indexof(off, datum.series) < 0"}
DIM = {"condition": {"test": "hl != '' && datum.series != hl", "value": 0.15}, "value": 1}


def axis_x_alpha(lo=0.08, hi=0.52):
    return {"field": "alpha", "type": "quantitative", "title": "tolerance α", "scale": {"domain": [lo, hi], "nice": False},
            "axis": {"values": [0.1, 0.2, 0.3, 0.4, 0.5], "labelOverlap": False, "format": ".1f", "grid": False}}


def series_scales(case, keys):
    labels = [LAB[case][k] for k in keys]
    return dict(stroke={"field": "series", "type": "nominal", "legend": None, "scale": {"domain": labels, "range": [STY[k]["c"] for k in keys]}},
                fill={"field": "series", "type": "nominal", "legend": None, "scale": {"domain": labels, "range": [STY[k]["fill"] for k in keys]}},
                shape={"field": "series", "type": "nominal", "legend": None, "scale": {"domain": labels, "range": [STY[k]["shape"] for k in keys]}},
                strokeWidth={"field": "series", "type": "ordinal", "sort": labels, "legend": None, "scale": {"domain": labels, "range": [STY[k]["w"] for k in keys]}})


def rule_lines(case, keys, data, field, ytitle, y_scale, fmt, x=None, extra_tip=None, sig=False):
    """Line with markers per rule against alpha, in the style of the v1 tolerance figures."""
    sc = series_scales(case, keys)
    x = x or axis_x_alpha()
    y = {"field": field, "type": "quantitative", "title": ytitle, "scale": y_scale, "axis": {"grid": False}}
    tip = [{"field": "series", "title": "rule"}, {"field": "alpha", "title": "α"}, {"field": field, "format": fmt, "title": TIPS.get(field, "value")}]
    tip += extra_tip or []
    tr = data.pop("transform", []) if "transform" in data else []
    layers = [{"data": data, "transform": tr + [OFF], "mark": {"type": "line"},
               "encoding": {"x": x, "y": y, "stroke": sc["stroke"], "strokeWidth": sc["strokeWidth"], "opacity": DIM}},
              {"data": data, "transform": tr + [OFF], "mark": {"type": "point", "filled": True, "size": 34, "strokeWidth": 1.3},
               "encoding": {"x": x, "y": y, "stroke": sc["stroke"], "fill": sc["fill"], "shape": sc["shape"], "opacity": DIM, "tooltip": tip}}]
    if sig:
        layers.append({"data": data, "transform": tr + [OFF, {"filter": "datum.sig"}, {"calculate": "'significantly above α (Holm)'", "as": "note"}],
                       "mark": {"type": "point", "shape": "circle", "filled": False, "size": 150, "stroke": BAD, "strokeWidth": 1.3},
                       "encoding": {"x": x, "y": y, "opacity": DIM, "tooltip": tip + [{"field": "note", "title": "test"}]}})
    return layers


def risk_line(lo, hi, label=None, at=None, angle_box=None, ha="center"):
    """Dashed red line risk = alpha, with a label rotated along it (angle from the plotted aspect ratio)."""
    lay = [{"data": {"values": [{"alpha": lo, "y": lo}, {"alpha": hi, "y": hi}]}, "mark": {"type": "line", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.1},
            "encoding": {"x": {"field": "alpha", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}}}]
    if label:
        xr, yr = angle_box
        lay.append({"data": {"values": [{"alpha": at[0], "y": at[1], "t": label}]},
                    "mark": {"type": "text", "color": ALPHA_RED, "fontSize": 11, "align": ha, "baseline": "bottom",
                             "angle": {"expr": f"360 - atan((height / {yr}) / (width / {xr})) * 180 / PI"}},
                    "encoding": {"x": {"field": "alpha", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "t"}}})
    return lay


def text_layer(values, xf, yf, xtype="quantitative", **mark):
    """Direct labels with a white halo, as the path effects of the v1 figures."""
    m = {"type": "text", "fontSize": 11, **mark}
    enc = {"x": {"field": xf, "type": xtype}, "y": {"field": yf, "type": "quantitative"}, "text": {"field": "text"}}
    halo = {"data": {"values": values}, "mark": {**m, "stroke": "#ffffff", "strokeWidth": 3, "strokeJoin": "round"}, "encoding": enc}
    return [halo, {"data": {"values": values}, "mark": m, "encoding": {**enc, "color": {"field": "col", "type": "nominal", "scale": None}}}]


# ---------------------------------------------------------------------------------------------- v1 figures as specs
def fig_tolerance_flood():
    k = ["national", "plugin", "geo"]
    D = {"name": "f_tol_flood"}
    xa = {"field": "year", "type": "quantitative", "title": "water year", "scale": {"domain": [2007, 2018], "nice": False},
          "axis": {"values": [2007, 2010, 2013, 2016], "labelOverlap": False, "format": "d", "grid": False}}
    ya = {"field": "v", "type": "quantitative", "title": "alert multiplier λ", "scale": {"domain": [0, 1.05], "nice": False},
          "axis": {"values": [0, 0.2, 0.4, 0.6, 0.8, 1.0], "labelOverlap": False, "grid": False}}
    hov = {"param": "reg", "empty": False}
    tip = [{"field": "name", "title": "region"}, {"field": "year", "title": "water year"}, {"field": "v", "format": ".3f", "title": "λ"}]
    a = unit(200, [
        {"data": {"name": "f_set_flood"}, "transform": [{"filter": "!datum.named && datum.name != 'standard CRC'"}, OFF],
         "mark": {"type": "line"}, "encoding": {"x": xa, "y": ya, "detail": {"field": "name"}, "opacity": DIM,
                                                "stroke": {"condition": {**hov, "value": GEO_BLUE}, "value": "#D5D5D5"},
                                                "strokeWidth": {"condition": {**hov, "value": 2.2}, "value": 0.9}}},
        {"data": {"name": "f_set_flood"}, "transform": [{"filter": "datum.name == 'standard CRC'"}, OFF],
         "mark": {"type": "line", "color": NAT_GREY, "strokeDash": [5, 3], "strokeWidth": 2}, "encoding": {"x": xa, "y": ya, "opacity": DIM, "tooltip": tip}},
        {"data": {"name": "f_set_flood"}, "transform": [{"filter": "datum.named"}, OFF],
         "mark": {"type": "line", "strokeWidth": 1.9}, "encoding": {"x": xa, "y": ya, "detail": {"field": "name"}, "opacity": DIM,
                                                                    "stroke": {"field": "col", "type": "nominal", "scale": None}}},
        *text_layer_lab("f_setlab_flood"),
        {"data": {"name": "f_set_flood"}, "transform": [{"filter": "datum.name != 'standard CRC'"}, OFF],
         "params": [{"name": "reg", "select": {"type": "point", "fields": ["name"], "on": "pointerover", "clear": "pointerout"}}],
         "mark": {"type": "point", "filled": True, "size": 60, "color": GEO_BLUE}, "encoding": {"x": xa, "y": ya, "opacity": {"value": 0.004}, "tooltip": tip}}],
        params=SERIES_PARAMS)
    b = unit(200, risk_line(0.08, 0.52, "risk = α", (0.30, 0.335), (0.44, 0.52)) +
             rule_lines("flood", k, dict(D), "pooled", ["share not warned,", "all regions"], {"domain": [0, 0.52], "nice": False}, ".3f"), params=SERIES_PARAMS)
    c = unit(200, rule_lines("flood", k, dict(D), "nholm", ["regions significantly", "above α (of 17)"],
                             {"domain": [-0.3, 4.3], "nice": False}, "d") +
             [{"data": {"values": [{"alpha": 0.51, "y": 0.22, "t": "GeoCRC and|regional plug-in"}]},
               "mark": {"type": "text", "color": GEO_BLUE, "fontSize": 11, "align": "right", "baseline": "bottom", "lineBreak": "|", "dy": -13},
               "encoding": {"x": {"field": "alpha", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "t"}}}],
             params=SERIES_PARAMS)
    c["layer"][0]["encoding"]["y"]["axis"] = {"values": [0, 1, 2, 3, 4], "labelOverlap": False, "grid": False}
    c["layer"][1]["encoding"]["y"]["axis"] = {"values": [0, 1, 2, 3, 4], "labelOverlap": False, "grid": False}
    d = unit(200, rule_lines("flood", k, dict(D), "cost", "alert days per basin-year", {"type": "log", "domain": [3, 250], "nice": False}, ".1f"),
             params=SERIES_PARAMS)
    for lay in d["layer"]:
        lay["encoding"]["y"]["axis"] = {"values": [3, 10, 30, 100], "labelOverlap": False, "format": "d", "grid": False}
    return a, b, c, d


def text_layer_lab(name, xf="x", xtype="quantitative"):
    """Direct labels of panel a (names at the line ends), with halo; 'below' labels hang under their anchor."""
    enc = {"x": {"field": xf, "type": xtype}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "text"}}
    base = {"type": "text", "fontSize": 11, "align": "right", "baseline": {"expr": "datum.below ? 'top' : 'bottom'"}}
    return [{"data": {"name": name}, "mark": {**base, "stroke": "#ffffff", "strokeWidth": 3, "strokeJoin": "round"}, "encoding": enc},
            {"data": {"name": name}, "mark": base, "encoding": {**enc, "color": {"field": "col", "type": "nominal", "scale": None}}}]


def fig_tolerance_wildfire():
    k = ["national", "plugin", "geo"]
    D = {"name": "f_tol_wildfire"}
    xa = {"field": "year", "type": "quantitative", "title": "fire year", "scale": {"domain": [2015, 2024], "nice": False},
          "axis": {"values": [2015, 2018, 2021, 2024], "labelOverlap": False, "format": "d", "grid": False}}
    ya = {"field": "v", "type": "quantitative", "title": "cut-off (log)", "scale": {"type": "log", "domain": [0.008, 0.08], "nice": False},
          "axis": {"values": [0.01, 0.02, 0.05], "labelOverlap": False, "format": "~g", "grid": False}}
    hov = {"param": "reg", "empty": False}
    tip = [{"field": "name", "title": "area"}, {"field": "year", "title": "fire year"}, {"field": "v", "format": ".4f", "title": "cut-off"}]
    a = unit(200, [
        {"data": {"name": "f_set_wildfire"}, "transform": [{"filter": "!datum.named && datum.name != 'standard CRC'"}, OFF],
         "mark": {"type": "line"}, "encoding": {"x": xa, "y": ya, "detail": {"field": "name"}, "opacity": DIM,
                                                "stroke": {"condition": {**hov, "value": GEO_BLUE}, "value": "#D5D5D5"},
                                                "strokeWidth": {"condition": {**hov, "value": 2.2}, "value": 0.9}}},
        {"data": {"name": "f_set_wildfire"}, "transform": [{"filter": "datum.name == 'standard CRC'"}, OFF],
         "mark": {"type": "line", "color": NAT_GREY, "strokeDash": [5, 3], "strokeWidth": 2}, "encoding": {"x": xa, "y": ya, "opacity": DIM, "tooltip": tip}},
        {"data": {"name": "f_set_wildfire"}, "transform": [{"filter": "datum.named"}, OFF],
         "mark": {"type": "line", "strokeWidth": 1.9}, "encoding": {"x": xa, "y": ya, "detail": {"field": "name"}, "opacity": DIM,
                                                                    "stroke": {"field": "col", "type": "nominal", "scale": None}}},
        *text_layer_lab("f_setlab_wildfire"),
        {"data": {"name": "f_set_wildfire"}, "transform": [{"filter": "datum.name != 'standard CRC'"}, OFF],
         "params": [{"name": "reg", "select": {"type": "point", "fields": ["name"], "on": "pointerover", "clear": "pointerout"}}],
         "mark": {"type": "point", "filled": True, "size": 60, "color": GEO_BLUE}, "encoding": {"x": xa, "y": ya, "opacity": {"value": 0.004}, "tooltip": tip}}],
        params=SERIES_PARAMS)
    b = unit(200, risk_line(0.08, 0.52, "risk = α", (0.47, 0.52), (0.44, 0.55), ha="right") +
             rule_lines("wildfire", k, dict(D), "pooled", "share not flagged, all areas", {"domain": [0, 0.55], "nice": False}, ".3f"), params=SERIES_PARAMS)
    c = unit(200, rule_lines("wildfire", k, dict(D), "nholm", ["areas significantly above α", "(of 9)"], {"domain": [-0.3, 6], "nice": False}, "d") +
             [{"data": {"values": [{"alpha": 0.31, "y": 5.2, "t": "GeoCRC and regional plug-in"}]},
               "mark": {"type": "text", "color": GEO_BLUE, "fontSize": 11, "align": "center", "baseline": "bottom"},
               "encoding": {"x": {"field": "alpha", "type": "quantitative"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "t"}}}],
             params=SERIES_PARAMS)
    for lay in c["layer"][:2]:
        lay["encoding"]["y"]["axis"] = {"values": [0, 1, 2, 3, 4, 5], "labelOverlap": False, "grid": False}
    d = unit(200, rule_lines("wildfire", k, dict(D), "cost", "share of small fires flagged", {"domain": [0, 0.8], "nice": False}, ".3f"),
             params=SERIES_PARAMS)
    return a, b, c, d


def fig_tolerance_quake():
    k = ["national", "plugin", "bias", "geo"]
    xa = {"field": "date", "type": "temporal", "title": "event date", "axis": {"grid": False, "values": [{"year": 2010}, {"year": 2015}, {"year": 2020}, {"year": 2025}], "format": "%Y", "labelOverlap": False},
          "scale": {"domain": [{"year": 2006, "month": 6}, {"year": 2025, "month": 6}]}}
    ya = {"field": "v", "type": "quantitative", "title": "margin λ (MMI)", "scale": {"domain": [0, 4], "nice": False},
          "axis": {"values": [0, 1, 2, 3, 4], "labelOverlap": False, "grid": False}}
    tip = [{"field": "series", "title": "rule"}, {"field": "region"}, {"field": "date", "type": "temporal", "title": "date"}, {"field": "place"},
           {"field": "mag", "title": "magnitude"}, {"field": "v", "format": ".2f", "title": "margin (MMI)"}]
    geo = {"data": {"name": "f_set_earthquake"}, "transform": [{"filter": f"datum.series == '{LAB['earthquake']['geo']}' && !datum.deferred"}, OFF]}
    regcol = {"field": "region", "type": "nominal", "legend": None, "scale": {"domain": ["West", "CEUS"], "range": [REGC["West"], REGC["CEUS"]]}}
    a = unit(200, [
        {**geo, "mark": {"type": "line", "strokeWidth": 1.7}, "encoding": {"x": xa, "y": ya, "stroke": regcol, "opacity": DIM}},
        {**geo, "mark": {"type": "point", "filled": True, "size": 14, "strokeWidth": 0},
         "encoding": {"x": xa, "y": ya, "fill": regcol, "opacity": DIM, "tooltip": tip}},
        {"data": {"name": "f_set_earthquake"}, "transform": [{"filter": "datum.deferred"}, OFF, {"calculate": "0.25", "as": "y0"}, {"calculate": "'deferred by GeoCRC'", "as": "note"}],
         "mark": {"type": "point", "shape": "cross", "angle": 45, "filled": True, "size": 60, "color": HOLD},
         "encoding": {"x": xa, "y": {"field": "y0", "type": "quantitative"}, "opacity": DIM,
                      "tooltip": [{"field": "date", "type": "temporal", "title": "date"}, {"field": "place"}, {"field": "npast", "title": "earlier CEUS events"},
                                  {"field": "note", "title": "status"}]}},
        {"data": {"name": "f_set_earthquake"}, "transform": [{"filter": f"datum.series == '{LAB['earthquake']['national']}'"}, OFF],
         "mark": {"type": "line", "color": NAT_GREY, "strokeDash": [5, 3], "strokeWidth": 1.7}, "encoding": {"x": xa, "y": ya, "opacity": DIM, "tooltip": tip}},
        *[{"data": {"name": "f_setlab_earthquake"}, "transform": [{"filter": "datum.below != null"}],
           "mark": {"type": "text", "fontSize": 11, "align": "right", "baseline": {"expr": "datum.below ? 'top' : 'bottom'"},
                    "fontWeight": {"expr": "datum.bold ? 'bold' : 'normal'"}},
           "encoding": {"x": {"field": "date", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "text"},
                        "color": {"field": "col", "type": "nominal", "scale": None}}}],
        {"data": {"name": "f_setlab_earthquake"}, "transform": [{"filter": "datum.below == null"}],
         "mark": {"type": "text", "fontSize": 11, "align": "left", "baseline": "middle"},
         "encoding": {"x": {"field": "date", "type": "temporal"}, "y": {"field": "y", "type": "quantitative"}, "text": {"field": "text"},
                      "color": {"field": "col", "type": "nominal", "scale": None}}}], params=SERIES_PARAMS)
    xb = axis_x_alpha(0.03, 0.52)
    panels = []
    for reg, top in (("CEUS", 0.86), ("West", 0.55)):
        data = {"name": "f_tol_earthquake", "transform": [{"filter": f"datum.region == '{reg}'"}]}
        panels.append(unit(200, risk_line(0.03, 0.52) + rule_lines("earthquake", k, data, "loss", "share of places above issued",
                                                                     {"domain": [0, top], "nice": False}, ".3f", x=xb,
                                                                     extra_tip=[{"field": "p", "format": ".3f", "title": "p (Holm)"}], sig=True),
                           params=SERIES_PARAMS))
    data = {"name": "f_tol_earthquake", "transform": [{"filter": "datum.region == 'CEUS' && datum.area > 0"}]}
    d = unit(200, rule_lines("earthquake", k, data, "area", ["CEUS area issued ≥ VI", "(1,000 km² per event)"],
                             {"type": "log", "domain": [0.07, 45], "nice": False}, ".2f", x=xb), params=SERIES_PARAMS)
    for lay in d["layer"]:
        lay["encoding"]["y"]["axis"] = {"values": [0.3, 1, 3, 10, 30], "labelOverlap": False, "format": "~g", "grid": False}
    return a, panels[0], panels[1], d


def fig_basins():
    tip = [{"field": "name", "title": "region"}, {"field": "gauge", "title": "gauge"}, {"field": "floods", "title": "floods 2007–2018"},
           {"field": "miss", "format": ".2f", "title": "share not warned"}]
    sel = {"param": "reg", "empty": True}
    return unit(470, [
        {"data": {"name": "geo_flood"}, "params": [{"name": "reg", "select": {"type": "point", "fields": ["name"], "on": "pointerover", "clear": "pointerout"}}],
         "mark": {"type": "geoshape", "fill": "#F7F7F7", "stroke": "#555555", "strokeWidth": 0.6},
         "encoding": {"strokeWidth": {"condition": {"param": "reg", "empty": False, "value": 1.8}, "value": 0.6},
                      "tooltip": [{"field": "name", "title": "region"}]}},
        {"data": {"name": "basins"}, "mark": {"type": "circle", "stroke": "#333333", "strokeWidth": 0.4},
         "encoding": {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"},
                      "size": {"field": "fc", "type": "quantitative", "title": "floods per basin", "scale": {"type": "linear", "domain": [0, 40], "range": [18, 220]},
                               "legend": {"orient": "right", "direction": "vertical", "values": [5, 10, 20, 40], "symbolFillColor": "#D9D9D9",
                                          "symbolStrokeColor": "#333333", "labelExpr": "datum.value == 40 ? '≥ 40' : datum.label"}},
                      "fill": {"field": "miss", "type": "quantitative", "title": ["share of the basin's floods", "not warned, 2007–2018"],
                               "scale": {"domain": [0, 0.3, 1], "range": DIV},
                               "legend": {"orient": "right", "direction": "vertical", "gradientLength": 200, "values": [0, 0.3, 0.5, 1],
                                          "labelExpr": "datum.value == 0.3 ? 'α = 0.3' : datum.label"}},
                      "opacity": {"condition": {**sel, "value": 1}, "value": 0.12}, "tooltip": tip}}], projection=PROJ_NA)


def fig_short_history(xlim):
    order = ["3", "5", "9", "15", "all"]
    xk = {"field": "k", "type": "ordinal", "sort": order, "title": "earlier years with floods used (k)", "axis": {"labelAngle": 0, "grid": False},
          "scale": {"padding": 0.4}}
    dom = ["effective target", "worst region", "pooled"]
    sc = lambda rng: {"field": "series", "type": "ordinal", "sort": dom, "scale": {"domain": dom, "range": rng}, "legend": None}
    tip = [{"field": "series"}, {"field": "k"}, {"field": "v", "format": ".3f", "title": "share"}]
    a = unit(190, [
        {"data": {"values": [{"y": 0.3}]}, "mark": {"type": "rule", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.1},
         "encoding": {"y": {"field": "y", "type": "quantitative"}}},
        {"data": {"name": "f_sh_flood"}, "transform": [OFF], "mark": {"type": "line"},
         "encoding": {"x": xk, "y": {"field": "v", "type": "quantitative", "title": "share of floods not warned", "scale": {"domain": [0, 0.4], "nice": False},
                                     "axis": {"grid": False, "values": [0, 0.1, 0.2, 0.3, 0.4]}},
                      "stroke": sc([LATER, GEO_BLUE, GEO_BLUE]), "strokeWidth": sc([1.4, 1.4, 2.0]), "strokeDash": sc([[3, 1.5], [1, 0], [1, 0]]), "opacity": DIM}},
        {"data": {"name": "f_sh_flood"}, "transform": [OFF], "mark": {"type": "point", "filled": True, "strokeWidth": 1.2},
         "encoding": {"x": xk, "y": {"field": "v", "type": "quantitative"}, "stroke": sc([LATER, GEO_BLUE, GEO_BLUE]),
                      "fill": sc(["#ffffff", "#ffffff", GEO_BLUE]), "size": sc([16, 30, 36]), "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)
    b = unit(190, [
        {"data": {"name": "f_sh_days"}, "mark": {"type": "line", "color": GEO_BLUE, "strokeWidth": 2, "point": {"filled": True, "size": 36, "color": GEO_BLUE}},
         "encoding": {"x": xk, "y": {"field": "v", "type": "quantitative", "title": "alert days per basin-year",
                                     "scale": {"type": "log", "domain": [10, 150], "nice": False}, "axis": {"values": [10, 20, 50, 100], "labelOverlap": False, "format": "d", "grid": False}},
                      "tooltip": [{"field": "k"}, {"field": "v", "format": ".1f", "title": "alert days"}]}},
        {"data": {"name": "f_sh_days"}, "transform": [{"calculate": "format(datum.v, '.0f')", "as": "t"}],
         "mark": {"type": "text", "fontSize": 11, "color": "#333333", "baseline": "bottom",
                  "align": {"expr": "datum.flat ? 'center' : 'left'"}, "dx": {"expr": "datum.flat ? 0 : 4"}, "dy": {"expr": "datum.flat ? -5 : -3"}},
         "encoding": {"x": xk, "y": {"field": "v", "type": "quantitative"}, "text": {"field": "t"}}}])
    xe = {"field": "npast", "type": "quantitative", "title": "earlier CEUS events", "scale": {"domain": list(xlim), "nice": False}, "axis": {"grid": False}}
    hatch = {"data": {"name": "f_sh_hatch"}, "mark": {"type": "rect", "fill": "url(#hatch)"},
             "encoding": {"x": {"field": "a", "type": "quantitative"}, "x2": {"field": "b"}, "tooltip": {"value": "deferred: fewer than nine earlier CEUS events"}}}
    tipe = [{"field": "date", "type": "temporal", "title": "date"}, {"field": "place"}, {"field": "npast", "title": "earlier CEUS events"},
            {"field": "loss", "format": ".3f", "title": "share underestimated"}, {"field": "lam", "format": ".2f", "title": "margin (MMI)"},
            {"field": "eff", "format": ".3f", "title": "effective target"}]
    cert = {"data": {"name": "f_sh_ceus"}, "transform": [{"filter": "!datum.deferred"}]}
    c = unit(190, [hatch,
                   {"data": {"values": [{"y": 0.1}]}, "mark": {"type": "rule", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.1},
                    "encoding": {"y": {"field": "y", "type": "quantitative"}}},
                   {"data": {"name": "f_sh_ceus"}, "mark": {"type": "line", "color": LATER, "strokeDash": [3, 1.5], "strokeWidth": 1.4},
                    "encoding": {"x": xe, "y": {"field": "eff", "type": "quantitative"}}},
                   {**cert, "mark": {"type": "point", "filled": True, "size": 30, "color": GEO_BLUE},
                    "encoding": {"x": xe, "y": {"field": "loss", "type": "quantitative", "title": "share of places underestimated",
                                                "scale": {"domain": [0, 0.12], "nice": False}, "axis": {"grid": False, "values": [0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12]}},
                                 "tooltip": tipe}}])
    d = unit(190, [{**hatch, "encoding": {**hatch["encoding"]}},
                   {**cert, "mark": {"type": "line", "color": GEO_BLUE, "strokeWidth": 1.7, "point": {"filled": True, "size": 22, "color": GEO_BLUE}},
                    "encoding": {"x": xe, "y": {"field": "lam", "type": "quantitative", "title": "margin λ (MMI)", "scale": {"domain": [0, 4.2], "nice": False},
                                                "axis": {"grid": False, "values": [0, 1, 2, 3, 4]}}, "tooltip": tipe}}])
    return a, b, c, d


def fig_regions():
    lonlat = {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"}}
    tipf = [{"field": "properties.no", "title": "no."}, {"field": "properties.name", "title": "region"}, {"field": "properties.HYBAS_ID", "title": "HydroBASINS ID"},
            {"field": "properties.area", "format": ",.0f", "title": "area (km²)"}, {"field": "properties.gauges", "title": "study gauges"}]

    def sbar(name):
        return [{"data": {"name": name}, "mark": {"type": "rule", "color": "#262626", "strokeWidth": 2.2},
                 "encoding": {**lonlat, "longitude2": {"field": "lon2"}, "latitude2": {"field": "lat2"}}},
                {"data": {"name": name}, "mark": {"type": "text", "fontSize": 11, "color": "#262626", "baseline": "bottom"},
                 "encoding": {"longitude": {"field": "tlon", "type": "quantitative"}, "latitude": {"field": "tlat", "type": "quantitative"}, "text": {"field": "text"}}}]
    hov = {"param": "reg", "empty": False}
    a = unit(430, [
        {"data": {"name": "geo_flood_land"}, "mark": {"type": "geoshape", "fill": "#F2F2F2", "stroke": "#ffffff", "strokeWidth": 0.5}},
        {"data": {"name": "geo_flood"}, "params": [{"name": "reg", "select": {"type": "point", "fields": ["name"], "on": "pointerover", "clear": "pointerout"}}],
         "mark": {"type": "geoshape", "stroke": "#ffffff"},
         "encoding": {"fill": {"field": "fill", "type": "nominal", "scale": None},
                      "stroke": {"condition": {**hov, "value": "#262626"}, "value": "#ffffff"},
                      "strokeWidth": {"condition": {**hov, "value": 1.8}, "value": 0.9}, "tooltip": tipf}},
        {"data": {"name": "gauges"}, "mark": {"type": "circle", "size": 2.2, "color": "#4D4D4D", "opacity": 0.6}, "encoding": lonlat},
        {"data": {"name": "lab_flood"}, "mark": {"type": "text", "fontSize": 12, "fontWeight": "bold", "stroke": "#ffffff", "strokeWidth": 3, "strokeJoin": "round"},
         "encoding": {**lonlat, "text": {"field": "no"}}},
        {"data": {"name": "lab_flood"}, "mark": {"type": "text", "fontSize": 12, "fontWeight": "bold", "color": "#262626"},
         "encoding": {**lonlat, "text": {"field": "no"}, "tooltip": [{"field": "no", "title": "no."}, {"field": "name", "title": "region"}]}},
        *sbar("sb_flood")], projection=PROJ_NA)
    lead = {"data": {"name": "lab_wildfire"}, "transform": [{"filter": "datum.leader"}], "mark": {"type": "rule", "color": "#5E5E5E", "strokeWidth": 0.7},
            "encoding": {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"},
                         "longitude2": {"field": "tlon"}, "latitude2": {"field": "tlat"}}}
    gl = {"longitude": {"field": "tlon", "type": "quantitative"}, "latitude": {"field": "tlat", "type": "quantitative"}, "text": {"field": "t"}}
    gtr = [{"calculate": "datum.short + '|' + format(datum.large, ',')", "as": "t"}]
    b = unit(230, [
        {"data": {"name": "geo_wildfire"}, "mark": {"type": "geoshape", "stroke": "#ffffff", "strokeWidth": 1},
         "encoding": {"fill": {"field": "fill", "type": "nominal", "scale": None},
                      "tooltip": [{"field": "properties.name", "title": "area"}, {"field": "properties.large", "format": ",", "title": "large fires 2015–2024"}]}},
        lead,
        {"data": {"name": "lab_wildfire"}, "transform": gtr, "mark": {"type": "text", "fontSize": 11, "lineBreak": "|", "stroke": "#ffffff", "strokeWidth": 3,
                                                                       "strokeJoin": "round", "lineHeight": 12}, "encoding": gl},
        {"data": {"name": "lab_wildfire"}, "transform": gtr, "mark": {"type": "text", "fontSize": 11, "lineBreak": "|", "color": "#262626", "lineHeight": 12},
         "encoding": {**gl, "tooltip": [{"field": "name", "title": "area"}, {"field": "large", "format": ",", "title": "large fires 2015–2024"}]}},
        *sbar("sb_wildfire")], projection=PROJ_US)
    tipq = [{"field": "date", "type": "temporal", "title": "date"}, {"field": "place"}, {"field": "mag", "title": "magnitude"}, {"field": "region"},
            {"field": "kind", "title": "use"}]
    ev = {"data": {"name": "events"}}
    ql = {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"}, "text": {"field": "text"}}
    c = unit(250, [
        {"data": {"name": "geo_nshm"}, "mark": {"type": "geoshape", "strokeWidth": 0},
         "encoding": {"fill": {"field": "fill", "type": "nominal", "scale": None}, "tooltip": [{"field": "properties.name", "title": "region"}]}},
        {"data": {"name": "geo_nshm_line"}, "mark": {"type": "geoshape", "filled": False, "stroke": "#4D4D4D", "strokeDash": [4, 2], "strokeWidth": 1.2}},
        {**ev, "transform": [{"filter": "datum.kind == 'calibration only'"}], "mark": {"type": "circle", "filled": False, "stroke": "#333333", "strokeWidth": 0.8},
         "encoding": {**lonlat, "size": {"field": "sz", "type": "quantitative", "scale": None}, "tooltip": tipq}},
        {**ev, "transform": [{"filter": "datum.kind != 'calibration only'"}], "mark": {"type": "circle", "color": "#333333", "stroke": "#ffffff", "strokeWidth": 0.5, "opacity": 1},
         "encoding": {**lonlat, "size": {"field": "sz", "type": "quantitative", "scale": None}, "tooltip": tipq}},
        {**ev, "transform": [{"filter": "datum.kind == 'deferred'"}, {"calculate": "datum.sz * 1.6 + 30", "as": "sx"}],
         "mark": {"type": "point", "shape": "cross", "angle": 45, "filled": True, "color": "#B3261E", "stroke": "#ffffff", "strokeWidth": 0.6},
         "encoding": {**lonlat, "size": {"field": "sx", "type": "quantitative", "scale": None}, "tooltip": tipq}},
        {"data": {"name": "lab_quake"}, "transform": [{"filter": "datum.alon != null"}], "mark": {"type": "rule", "color": "#5E5E5E", "strokeWidth": 0.7},
         "encoding": {"longitude": {"field": "alon", "type": "quantitative"}, "latitude": {"field": "alat", "type": "quantitative"},
                      "longitude2": {"field": "lon"}, "latitude2": {"field": "lat"}}},
        {"data": {"name": "lab_quake"}, "mark": {"type": "text", "fontSize": 11, "lineBreak": "|", "stroke": "#ffffff", "strokeWidth": 3, "strokeJoin": "round",
                                                 "fontWeight": {"expr": "datum.bold ? 'bold' : 'normal'"}, "lineHeight": 12}, "encoding": ql},
        {"data": {"name": "lab_quake"}, "mark": {"type": "text", "fontSize": 11, "lineBreak": "|", "color": "#262626",
                                                 "fontWeight": {"expr": "datum.bold ? 'bold' : 'normal'"}, "lineHeight": 12}, "encoding": ql},
        *sbar("sb_quake")], projection=PROJ_US)
    return a, b, c


# ---------------------------------------------------------------------------------- charts for table-only content
def rule_enc(rules):
    sty = {"Standard CRC": STY["national"], "Regional plug-in": STY["plugin"], "GeoCRC": STY["geo"], "Bias correction + standard CRC": STY["bias"],
           "Other rule": STY["bias"]}
    dom = list(rules)
    f = lambda key: {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": dom, "range": [sty[x][key] for x in dom]}}
    return dict(stroke=f("c"), shape=f("shape"), fill=f("fill"))


def regional_dots(case, order, xmax):
    """Table O2.1 as a chart: mean loss and 95% interval per region and rule at the selected alpha; red ring where it fails."""
    rules = ["Standard CRC", "Regional plug-in", "GeoCRC"]
    flt = f"abs(datum.alpha - alpha) < 1e-6 && indexof({json.dumps(rules)}, datum.series) >= 0"
    enc = rule_enc(rules)
    y = {"field": "name", "type": "nominal", "sort": order, "title": None, "axis": {"labelLimit": 170, "grid": False}}
    yo = {"field": "series", "type": "nominal", "sort": rules}
    tip = [{"field": "name", "title": "region"}, {"field": "series", "title": "rule"}, {"field": "alpha", "title": "α"},
           {"field": "loss", "format": ".3f", "title": "mean loss"}, {"field": "lo", "format": ".2f", "title": "95% interval, low"},
           {"field": "hi", "format": ".2f", "title": "95% interval, high"}, {"field": "p", "format": ".3f", "title": "p (Holm)"},
           {"field": "units", "title": "scored units"}]
    src = {"data": {"name": f"sweep_{case}"}, "transform": [{"calculate": "datum.rule", "as": "series"}, {"filter": flt}, OFF]}
    x = {"field": "loss", "type": "quantitative", "title": "mean loss", "scale": {"domain": [0, xmax], "nice": False}}
    layers = [{"data": {"values": [{"k": 1}]}, "transform": [{"calculate": "alpha", "as": "a"}],
               "mark": {"type": "rule", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.2}, "encoding": {"x": {"field": "a", "type": "quantitative"}}},
              {**src, "mark": {"type": "rule", "strokeWidth": 1.4},
               "encoding": {"y": y, "yOffset": yo, "x": {**x, "field": "lo"}, "x2": {"field": "hi"}, "stroke": enc["stroke"], "opacity": DIM}},
              {**src, "mark": {"type": "point", "filled": True, "size": 40, "strokeWidth": 1.4},
               "encoding": {"y": y, "yOffset": yo, "x": x, **enc, "opacity": DIM, "tooltip": tip}},
              {"data": src["data"], "transform": src["transform"] + [{"filter": "datum.fail"}],
               "mark": {"type": "point", "shape": "circle", "size": 170, "filled": False, "stroke": BAD, "strokeWidth": 1.4},
               "encoding": {"y": y, "yOffset": yo, "x": x, "opacity": DIM, "tooltip": tip}}]
    return unit(len(order) * 33 + 10, layers, params=SERIES_PARAMS + [{"name": "alpha", "value": CASES[case]["alpha"]}])


def frontier_chart(case, ytitle, fmt):
    rules = ["Standard CRC", "Regional plug-in", "GeoCRC"] + (["Other rule"] if case != "wildfire" else [])
    enc = rule_enc(rules)
    src = {"data": {"name": "frontier"}, "transform": [{"filter": f"datum.case == '{case}'"}, {"calculate": "datum.rule", "as": "series"}, OFF]}
    x = {"field": "worst", "type": "quantitative", "title": "worst-region loss", "scale": {"domain": [0.09, 0.41], "nice": False}, "axis": {"grid": False}}
    y = {"field": "cost", "type": "quantitative", "title": ytitle, "scale": {"zero": True}, "axis": {"grid": False}}
    tip = [{"field": "note", "title": "rule"}, {"field": "worst", "title": "worst-region loss"}, {"field": "cost", "format": fmt, "title": ytitle}]
    return unit(190, [{**src, "mark": {"type": "line", "strokeWidth": 1.8}, "encoding": {"x": x, "y": y, "stroke": enc["stroke"], "opacity": DIM}},
                      {**src, "mark": {"type": "point", "filled": True, "size": 34, "strokeWidth": 1.3},
                       "encoding": {"x": x, "y": y, **enc, "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)


def power_chart(case, order):
    y = {"field": "name", "type": "nominal", "sort": order, "title": None, "axis": {"labelLimit": 170, "grid": False}}
    x = {"field": "excess", "type": "quantitative", "title": "detectable excess over α (80% power)", "scale": {"domain": [0, 0.45], "nice": False},
         "axis": {"values": [0, 0.1, 0.2, 0.3, 0.4], "labelOverlap": False}}
    tip = [{"field": "name", "title": "region"}, {"field": "series", "title": "test level"}, {"field": "excess", "format": ".3f", "title": "detectable excess"},
           {"field": "n", "title": "scored units"}, {"field": "sd", "format": ".3f"}, {"field": "sim", "format": ".2f", "title": "simulated power"}]
    lvl = {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": ["Holm-adjusted", "Unadjusted"], "range": ["#262626", "#ffffff"]}}
    return unit(len(order) * 22 + 20, [
        {"data": {"name": "power_wide"}, "transform": [{"filter": f"datum.case == '{case}'"}], "mark": {"type": "rule", "color": "#BDBDBD", "strokeWidth": 1.4},
         "encoding": {"y": y, "x": {**x, "field": "unadj"}, "x2": {"field": "holm"}}},
        {"data": {"name": "power"}, "transform": [{"filter": f"datum.case == '{case}'"}, OFF],
         "mark": {"type": "point", "filled": True, "size": 44, "stroke": "#262626", "strokeWidth": 1.3},
         "encoding": {"y": y, "x": x, "fill": lvl, "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)


def chance_chart():
    y = {"field": "label", "type": "nominal", "title": None, "axis": {"labelLimit": 240, "grid": False}}
    x = {"field": "q05", "type": "quantitative", "title": "regions with a mean loss above α", "scale": {"domain": [-0.5, 12], "nice": False},
         "axis": {"values": [0, 2, 4, 6, 8, 10, 12], "labelOverlap": False}}
    tip = [{"field": "label", "title": "case"}, {"field": "median", "title": "chance, median"}, {"field": "q05", "title": "chance, 5th percentile"},
           {"field": "q95", "title": "chance, 95th percentile"}, {"field": "observed", "title": "GeoCRC, observed"}]
    return unit(110, [
        {"data": {"name": "chance"}, "mark": {"type": "rule", "strokeWidth": 9, "color": "#D9D9D9", "strokeCap": "round"},
         "encoding": {"y": y, "x": x, "x2": {"field": "q95"}, "tooltip": tip}},
        {"data": {"name": "chance"}, "mark": {"type": "tick", "color": "#3A3A3A", "thickness": 2, "size": 18},
         "encoding": {"y": y, "x": {"field": "median", "type": "quantitative"}, "tooltip": tip}},
        {"data": {"name": "chance"}, "mark": {"type": "point", "filled": True, "size": 70, "color": GEO_BLUE, "stroke": "#ffffff", "strokeWidth": 1.4},
         "encoding": {"y": y, "x": {"field": "observed", "type": "quantitative"}, "tooltip": tip}}])


def realism_chart(case, order, alpha):
    data = {"data": {"name": f"realism_{case}"}}
    y = {"field": "row", "type": "nominal", "sort": order, "title": None, "axis": {"labelLimit": 230, "grid": False}}
    ar = {"data": {"values": [{"a": alpha}]}, "mark": {"type": "rule", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.2},
          "encoding": {"x": {"field": "a", "type": "quantitative"}}}
    if case == "earthquake":
        x = {"field": "loss", "type": "quantitative", "title": "share of places above the issued intensity", "scale": {"domain": [0, 0.92], "nice": False}}
        tip = [{"field": "row", "title": "predictor · rule"}, {"field": "series", "title": "region"}, {"field": "loss", "format": ".3f", "title": "loss"},
               {"field": "deferred", "title": "CEUS events deferred"}, {"field": "viw", "format": ".2f", "title": "VI miss, West"},
               {"field": "vic", "format": ".2f", "title": "VI miss, CEUS"}, {"field": "people", "format": ",.0f", "title": "people in CEUS"}]
        return unit(len(order) * 26 + 20, [ar,
            {**data, "transform": [{"calculate": "min(datum.west, datum.ceus)", "as": "lo"}, {"calculate": "max(datum.west, datum.ceus)", "as": "hi"}],
             "mark": {"type": "rule", "color": "#C8C8C8", "strokeWidth": 1.4}, "encoding": {"y": y, "x": {**x, "field": "lo"}, "x2": {"field": "hi"}}},
            {**data, "transform": [{"fold": ["west", "ceus"], "as": ["series", "loss"]}, {"calculate": "datum.series == 'west' ? 'West' : 'CEUS'", "as": "series"}, OFF],
             "mark": {"type": "point", "filled": True, "size": 52, "stroke": "#ffffff", "strokeWidth": 1},
             "encoding": {"y": y, "x": x, "fill": {"field": "series", "type": "nominal", "legend": None,
                                                    "scale": {"domain": ["West", "CEUS"], "range": [REGC["West"], REGC["CEUS"]]}},
                          "shape": {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": ["West", "CEUS"], "range": ["circle", "square"]}},
                          "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)
    tip = [{"field": "pred", "title": "predictor"}, {"field": "rule"}, {"field": "pooled", "format": ".3f", "title": "pooled loss"},
           {"field": "worst", "format": ".3f", "title": "worst-region loss"}, {"field": "above", "title": f"{CASES[case]['word']} above α"},
           {"field": "fail", "title": f"{CASES[case]['word']} failing"}]
    tip += ([{"field": "worstname", "title": "worst area"}, {"field": "small", "format": ".3f", "title": "share of small fires flagged"},
             {"field": "peryear", "format": ",.0f", "title": "small fires flagged per year"}] if case == "wildfire" else
            [{"field": "days", "format": ".1f", "title": "alert days per basin-year"}])
    x = {"field": "pooled", "type": "quantitative", "title": "loss", "scale": {"domain": [0, 1.02], "nice": False},
         "axis": {"values": [0, 0.2, 0.4, 0.6, 0.8, 1], "labelOverlap": False}}
    fl = {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": ["pooled loss", "worst region, fails", "worst region, no failure"],
                                                                          "range": ["#ffffff", BAD, DIV[0]]}}
    st = {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": ["pooled loss", "worst region, fails", "worst region, no failure"],
                                                                          "range": ["#5E5E5E", "#ffffff", "#ffffff"]}}
    return unit(len(order) * 26 + 20, [ar,
        {**data, "mark": {"type": "rule", "color": "#C8C8C8", "strokeWidth": 1.4}, "encoding": {"y": y, "x": x, "x2": {"field": "worst"}}},
        {**data, "transform": [{"calculate": "'pooled loss'", "as": "series"}, OFF], "mark": {"type": "point", "filled": True, "size": 46, "strokeWidth": 1.3},
         "encoding": {"y": y, "x": x, "fill": fl, "stroke": st, "opacity": DIM, "tooltip": tip}},
        {**data, "transform": [{"calculate": "datum.fail > 0 ? 'worst region, fails' : 'worst region, no failure'", "as": "series"}, OFF],
         "mark": {"type": "point", "filled": True, "size": 56, "strokeWidth": 1},
         "encoding": {"y": y, "x": {**x, "field": "worst"}, "fill": fl, "stroke": st, "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)


ZONE_STY = {"Standard CRC: one λ for all basins": dict(c=NAT_GREY, shape="square", fill=NAT_GREY, w=1.6),
            "GeoCRC: one λ per region of level 2 (8 regions)": dict(c="#7FA7D9", shape="circle", fill="#ffffff", w=1.6),
            "GeoCRC: one λ per region of level 3 (17; main)": dict(c=GEO_BLUE, shape="circle", fill=GEO_BLUE, w=2.1),
            "GeoCRC: one λ per region of level 4 (48)": dict(c="#0B2F66", shape="diamond", fill="#ffffff", w=1.6)}


def zoning_charts():
    """Scale and zoning (v1 Table S10) as lines against the audit level, one line per calibration, in the style of the
    tolerance figures: regions failing, share of audited regions above alpha, worst regional loss."""
    dom = list(ZONE_STY)
    sc = lambda key: {"field": "series", "type": "nominal", "legend": None, "scale": {"domain": dom, "range": [ZONE_STY[k][key] for k in dom]}}
    x = {"field": "nreg", "type": "ordinal", "title": "losses checked on the regions of", "sort": [8, 17, 48], "scale": {"padding": 0.35},
         "axis": {"labelAngle": 0, "grid": False, "labelExpr": "datum.value == 8 ? '8 (level 2)' : datum.value == 17 ? '17 (level 3)' : '48 (level 4)'"}}
    tip = [{"field": "series", "title": "calibration"}, {"field": "audit", "title": "losses checked on"}, {"field": "above", "title": "regions above α"},
           {"field": "share", "format": ".2f", "title": "share above α"}, {"field": "fail", "title": "regions failing"},
           {"field": "worst", "format": ".2f", "title": "worst regional loss"}]

    def lines(field, title, scale, axis, extra=()):
        y = {"field": field, "type": "quantitative", "title": title, "scale": scale, "axis": {"grid": False, **axis}}
        return unit(210, [*extra,
                          {"data": {"name": "zoning"}, "transform": [OFF], "mark": {"type": "line"},
                           "encoding": {"x": x, "y": y, "stroke": sc("c"), "strokeWidth": {**sc("w"), "type": "ordinal", "sort": dom}, "opacity": DIM}},
                          {"data": {"name": "zoning"}, "transform": [OFF], "mark": {"type": "point", "filled": True, "size": 40, "strokeWidth": 1.3},
                           "encoding": {"x": x, "y": y, "stroke": sc("c"), "fill": sc("fill"), "shape": sc("shape"), "opacity": DIM, "tooltip": tip}}],
                    params=SERIES_PARAMS)
    a = lines("fail", "regions significantly above α", {"domain": [-0.3, 5.5], "nice": False}, {"values": [0, 1, 2, 3, 4, 5], "format": "d"},
              extra=[{"data": {"values": [{"nreg": 17, "fail": 0.25, "t": "GeoCRC: none"}]},
                      "mark": {"type": "text", "color": GEO_BLUE, "fontSize": 11, "baseline": "bottom"},
                      "encoding": {"x": {"field": "nreg", "type": "ordinal"}, "y": {"field": "fail", "type": "quantitative"}, "text": {"field": "t"}}}])
    b = lines("share", "share of audited regions above α", {"domain": [0, 0.45], "nice": False}, {"values": [0, 0.1, 0.2, 0.3, 0.4], "format": ".1f"})
    c = lines("worst", "worst regional loss", {"domain": [0.2, 0.75], "nice": False}, {"values": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "format": ".1f"},
              extra=[{"data": {"values": [{"y": 0.3}]}, "mark": {"type": "rule", "color": ALPHA_RED, "strokeDash": [4, 3], "strokeWidth": 1.1},
                      "encoding": {"y": {"field": "y", "type": "quantitative"}}}])
    return a, b, c


def trend_chart(order):
    y = {"field": "row", "type": "nominal", "sort": order, "title": None, "axis": {"labelLimit": 200, "grid": False}}
    x = {"field": "early", "type": "quantitative", "title": "mean unit loss", "scale": {"domain": [0, 0.3], "nice": False}}
    enc = rule_enc(["Standard CRC", "GeoCRC"])
    tip = [{"field": "case"}, {"field": "series", "title": "rule"}, {"field": "years"}, {"field": "units"}, {"field": "early", "format": ".3f", "title": "first half"},
           {"field": "late", "format": ".3f", "title": "second half"}, {"field": "slope", "format": "+.4f", "title": "slope per year"},
           {"field": "p", "format": ".3f", "title": "p (permutation)"}]
    D = {"data": {"name": "trend"}, "transform": [OFF]}
    return unit(len(order) * 30 + 20, [
        {**D, "mark": {"type": "rule", "strokeWidth": 1.6}, "encoding": {"y": y, "x": x, "x2": {"field": "late"}, "stroke": enc["stroke"], "opacity": DIM}},
        {**D, "mark": {"type": "point", "filled": True, "size": 46, "fill": "#ffffff", "strokeWidth": 1.5},
         "encoding": {"y": y, "x": x, "stroke": enc["stroke"], "shape": enc["shape"], "opacity": DIM, "tooltip": tip}},
        {**D, "mark": {"type": "point", "filled": True, "size": 50, "strokeWidth": 1.5},
         "encoding": {"y": y, "x": {**x, "field": "late"}, **enc, "opacity": DIM, "tooltip": tip}}], params=SERIES_PARAMS)


# ----------------------------------------------------------------------------------------------------------- tables
def tables(rows, summ, fr, P, X9, wf, fl, eq, Z, BR, SH, TT):
    T = {}
    reg = pd.read_csv(HERE / "regions_flood.csv", dtype={"hybas_id": str})
    T["t_o1"] = dict(cols=[("No.", "r"), ("Region", "l"), ("HydroBASINS ID", "r"), ("Area (1,000 km²)", "r"), ("Study gauges", "r")],
                     rows=[[C(str(x.no), x.no), C(x.region), C(x.hybas_id), C(f"{x.area_km2 / 1000:,.0f}", x.area_km2), C(f"{x.study_gauges:,}", x.study_gauges)]
                           for x in reg.itertuples()],
                     foot=[["", "All regions", "", f"{reg.area_km2.sum() / 1000:,.0f}", f"{reg.study_gauges.sum():,}"]], name="flood_regions")
    out = []
    for case, c in CASES.items():
        d = rows[(rows.case == case) & np.isclose(rows.alpha, c["alpha"])]
        for reg_ in d[d.rule == "Standard CRC"].sort_values("loss", ascending=False).region:
            cells = [C(c["title"]), C(c["names"].get(reg_, reg_))]
            for rule in ("Standard CRC", "GeoCRC", "Regional plug-in"):
                x = d[(d.rule == rule) & (d.region == reg_)].iloc[0]
                cells += [C(f"{x.loss:.3f} [{x.lo:.2f}, {x.hi:.2f}]", x.loss, x.fail), C(p_fmt(x.p), x.p)]
            out.append(cells)
    T["t_o2"] = dict(cols=[("Case", "l"), ("Region", "l")] + [(h, "r") for _ in range(3) for h in ("Loss [95% CI]", "p (Holm)")],
                     groups=[("", 2), ("Standard CRC", 2), ("GeoCRC", 2), ("Regional plug-in", 2)], rows=out, name="regional_results")
    title = {k: v["title"] for k, v in CASES.items()}
    T["t_o3"] = dict(cols=[("Case", "l"), ("Region", "l"), ("n", "r"), ("sd", "r"), ("Holm-adjusted", "r"), ("Unadjusted", "r"), ("Simulated power", "r")],
                     groups=[("", 4), ("Detectable excess", 2), ("", 1)],
                     rows=[[C(title[x.case]), C(x.name), C(str(x.n), x.n), C(f"{x.sd_used:.3f}", x.sd_used), C(f"{x.mde_holm:.3f}", x.mde_holm),
                            C(f"{x.mde_unadjusted:.3f}", x.mde_unadjusted), C(f"{x.sim_power_at_mde:.2f}", x.sim_power_at_mde)]
                           for case in CASES for x in P[P.case == case].sort_values("name").itertuples()], name="power")
    T["t_o3b"] = dict(cols=[("Case", "l"), ("Regions", "r"), ("Units per region", "r"), ("GeoCRC above α", "r"), ("Chance, median", "r"), ("Chance, 90% interval", "r")],
                      rows=[[C(f"{x.case}, α = {x.alpha:g}"), C(str(x.regions), x.regions), C(x.units_per_region.replace("10-10", "10").replace("-", "–")),
                             C(str(x.observed_above), x.observed_above), C(f"{x.null_median:.0f}", x.null_median), C(f"{x.null_q05:.0f}–{x.null_q95:.0f}", x.null_q05)]
                            for x in X9.itertuples()], name="chance")
    out = []
    for case, c in CASES.items():
        s = summ[summ.case == case]
        for a in sorted(s.alpha.unique()):
            g, n = s[(s.alpha == a) & (s.rule == "GeoCRC")].iloc[0], s[(s.alpha == a) & (s.rule == "Standard CRC")].iloc[0]
            out.append([C(c["title"]), C(f"{a:.2f}", a), C(str(n.above), n.above), C(str(g.above), g.above), C(str(n.fail), n.fail, n.fail > 0),
                        C(str(g.fail), g.fail, g.fail > 0), C(c["cf"].format(n.cost), n.cost), C(c["cf"].format(g.cost), g.cost),
                        C(share(g.deferred) if g.deferred == 0 else f"{g.deferred:.2f}", g.deferred), C(share(g.noninf) if g.noninf == 0 else f"{g.noninf:.2f}", g.noninf)])
    T["t_o4"] = dict(cols=[("Case", "l"), ("α", "r"), ("Standard", "r"), ("GeoCRC", "r"), ("Standard", "r"), ("GeoCRC", "r"), ("Standard", "r"),
                           ("GeoCRC", "r"), ("Deferred", "r"), ("Non-informative", "r")],
                     groups=[("", 2), ("Regions above α", 2), ("Failing regions", 2), ("Mean cost", 2), ("GeoCRC units", 2)], rows=out, name="tolerance_sweep")
    out = []
    fmt = {"flood": "{:.0f}", "wildfire": "{:.2f}", "earthquake": "{:.2f}"}
    for case, c in CASES.items():
        for lv in sorted({0.2, 0.3, c["alpha"]}):
            d = fr[(fr.case == case) & np.isclose(fr.worst, lv)].set_index("rule").cost
            out.append([C(c["title"]), C(f"{lv:.2f}", lv)] + [C(fmt[case].format(d[k]), d[k]) if k in d else C("–", -1)
                                                             for k in ("Standard CRC", "GeoCRC", "Regional plug-in", "Other rule")])
    T["t_o4b"] = dict(cols=[("Case", "l"), ("Worst-region loss", "r"), ("Standard CRC", "r"), ("GeoCRC", "r"), ("Regional plug-in", "r"), ("Other rule", "r")],
                      groups=[("", 2), ("Cost at this protection", 4)], rows=out, name="equal_protection")
    T["t_o5a"] = dict(cols=[("Predictor", "l"), ("Rule", "l"), ("Pooled loss", "r"), ("Above α", "r"), ("Failing", "r"), ("Name", "l"),
                            ("Loss", "r"), ("Spread (p)", "r"), ("Share", "r"), ("Per year", "r")],
                      groups=[("", 3), ("Areas", 2), ("Worst area", 2), ("", 1), ("Small fires flagged", 2)],
                      rows=[[C(x["pred"]), C(x["rule"]), C(f"{x['pooled']:.3f}", x["pooled"]), C(str(x["above"]), x["above"]),
                             C(str(x["fail"]), x["fail"], x["fail"] > 0), C(x["worstname"]), C(f"{x['worst']:.3f}", x["worst"]),
                             C(f"{x['spread']:.3f} ({p_fmt(x['pperm'])})", x["spread"]), C(f"{x['small']:.3f}", x["small"]),
                             C(f"{x['peryear']:,.0f}", x["peryear"])] for x in wf], name="realism_wildfire")
    T["t_o5b"] = dict(cols=[("Alert scale", "l"), ("Rule", "l"), ("Pooled loss", "r"), ("Above α", "r"), ("Failing", "r"), ("Worst region", "r"),
                            ("Spread (p)", "r"), ("Alert days", "r"), ("Non-informative", "r")],
                      groups=[("", 3), ("Regions", 2), ("", 4)],
                      rows=[[C(x["pred"]), C(x["rule"]), C(f"{x['pooled']:.3f}", x["pooled"]), C(str(x["above"]), x["above"]),
                             C(str(x["fail"]), x["fail"], x["fail"] > 0), C(f"{x['worst']:.3f}", x["worst"]),
                             C(f"{x['spread']:.3f} ({p_fmt(x['pperm'])})", x["spread"]), C(f"{x['days']:.1f}", x["days"]),
                             C(share(x["noninf"]) if x["noninf"] == 0 else f"{x['noninf']:.2f}", x["noninf"])] for x in fl], name="realism_flood")
    T["t_o5c"] = dict(cols=[("Predictor", "l"), ("Rule", "l"), ("West", "r"), ("CEUS", "r"), ("CEUS deferred", "r"), ("Spread (p)", "r"),
                            ("West", "r"), ("CEUS", "r"), ("People in CEUS", "r")],
                      groups=[("", 2), ("Loss", 2), ("", 2), ("VI miss", 2), ("", 1)],
                      rows=[[C(x["pred"]), C(x["rule"]), C(f"{x['west']:.3f}", x["west"]), C(f"{x['ceus']:.3f}", x["ceus"]), C(str(x["deferred"]), x["deferred"]),
                             C(f"{x['spread']:.3f} ({p_fmt(x['pperm'])})", x["spread"]), C(f"{x['viw']:.2f}", x["viw"]), C(f"{x['vic']:.2f}", x["vic"]),
                             C(f"{x['people']:,.0f}", x["people"])] for x in eq], name="realism_earthquake")
    V = {"fail": "fails", "hold": "holds", "na": "–"}
    T["t_o6"] = dict(cols=[("Case", "l"), ("Variant", "l"), ("Standard CRC", "l"), ("GeoCRC", "l")],
                     rows=[[C(c), C(f"{a}: {b}"), C(f"{V[sv]}; {st}" if sv != "na" else st), C(f"{V[gv]}; {gt}" if gv != "na" else gt)]
                           for c, a, b, sv, st, gv, gt in ROBUST], name="robustness")
    out = []
    lab = {"standard CRC": "Standard CRC", "GeoCRC at L2": "GeoCRC, level 2 (8)", "GeoCRC at L3": "GeoCRC, level 3 (17; main)", "GeoCRC at L4": "GeoCRC, level 4 (48)"}
    for rule, d in Z.groupby("rule", sort=False):
        d = d.set_index("audit_level")
        cells = [C(lab[rule])]
        for a in ("L2", "L3", "L4"):
            h = int(d.loc[a, "above_holm"])
            cells += [C(str(int(d.loc[a, "above_point"])), int(d.loc[a, "above_point"])), C(str(h), h, h > 0), C(f"{d.loc[a, 'worst']:.2f}", d.loc[a, "worst"])]
        out.append(cells + [C(f"{d.iloc[0].alert_days:.1f}", d.iloc[0].alert_days)])
    T["t_o7"] = dict(cols=[("Calibrated at", "l")] + [(h, "r") for _ in range(3) for h in ("Above", "Failing", "Worst")] +
                     [("Alert days", "r")],
                     groups=[("", 1), ("Audited at level 2 (8)", 3), ("Level 3 (17)", 3), ("Level 4 (48)", 3), ("", 1)], rows=out, name="scale_zoning")
    T["t_o7b"] = dict(cols=[("Region", "l"), ("Basins with floods", "r"), ("Median floods", "r"), ("Basins above α", "r"), ("Basins with ≥10 floods", "r"),
                            ("Of these, above α", "r"), ("Region's mean loss", "r")],
                      rows=[[C(x.name), C(str(x.basins), x.basins), C(f"{x.floods_median:g}", x.floods_median), C(f"{x.share_above:.0%}", x.share_above),
                             C(str(x.basins_10), x.basins_10), C(f"{x.share_above_10:.0%}", x.share_above_10), C(f"{x.region_loss:.3f}", x.region_loss)]
                            for x in BR.itertuples()], name="basin_misses_by_region")
    T["t_o8"] = dict(cols=[("k", "r"), ("Past units, mean (range)", "r"), ("Effective target", "r"), ("Pooled loss", "r"), ("Worst region", "l"),
                           ("Worst loss", "r"), ("Above α", "r"), ("Failing", "r"), ("Non-informative", "r"), ("Alert days", "r")],
                     rows=[[C(x.k, 99 if x.k == "all" else int(x.k)), C(f"{x.n_mean:.1f} ({x.n_min}–{x.n_max})", x.n_mean), C(f"{x.eff_target_mean:.3f}", x.eff_target_mean),
                            C(f"{x.pooled:.3f}", x.pooled), C(FLOOD[str(x.worst_region)]), C(f"{x.worst:.3f}", x.worst), C(str(x.above_point), x.above_point),
                            C(str(x.above_holm), x.above_holm), C(f"{x.share_non_informative:.3f}", x.share_non_informative), C(f"{x.alert_days:.1f}", x.alert_days)]
                           for x in SH.itertuples()], name="short_history_flood")
    T["t_o9"] = dict(cols=[("Case", "l"), ("Rule", "l"), ("Years", "l"), ("Units", "r"), ("Early", "r"), ("Late", "r"), ("Slope", "r"), ("p", "r")],
                     rows=[[C(x.case), C(x.rule[0].upper() + x.rule[1:]), C(x.years.replace("-", "–")), C(str(x.units), x.units), C(f"{x.early:.3f}", x.early),
                            C(f"{x.late:.3f}", x.late), C(f"{x.slope_per_year:+.4f}".replace("-", "−"), x.slope_per_year),
                            C("<0.001" if x.p_perm < 0.001 else f"{x.p_perm:.3f}", x.p_perm)] for x in TT.itertuples()], name="time_trend")
    return T


# --------------------------------------------------------------------------------------------------- page blocks
# Robustness variants of v1 Section S7 (numbers copied from its audited text): case, short name, detail, then the verdict
# and key numbers for standard CRC and GeoCRC. fails = at least one region significantly above alpha (Holm); holds = none.
ROBUST = [
    ("Flood", "Basin attributes recomputed", "static basin indices recomputed on the training years; forecasts change by a median 1.9%",
     "fail", "3 regions significantly above α", "hold", "pooled 0.229; 18.5 alert days"),
    ("Flood", "Basin-years without observed flow dropped", "10% of scored basin-years; they carry no floods but count in alert days",
     "fail", "3 regions, as in the main analysis; alert days up 10–15%", "hold", "as in the main analysis; alert days up 10–15%"),
    ("Flood", "2-year level from out-of-sample forecasts", "forecasts of 1998–2006; lower by a median factor 0.95",
     "fail", "unchanged: only the uncalibrated reference uses this level", "hold", "unchanged"),
    ("Flood", "Flood runs less than seven days apart merged", "a check of the flood-event definition",
     "na", "not reported", "hold", "2 regions above 0.3 by point estimate; 19.5 alert days"),
    ("Flood", "5-year flow as the flood level", "floods are rarer and the units noisier",
     "fail", "3 regions; 6 above 0.3 by point estimate (Rio Grande 0.70)", "hold", "4 above 0.3 by point estimate (worst, Rio Grande 0.53); 11.3 alert days"),
    ("Wildfire", "Reporting agency and land owner as features", "AUC 0.778, α = 0.25; they describe how a fire entered the database",
     "fail", "Eastern Area 0.327; pooled 0.229", "hold", "pooled 0.220"),
    ("Earthquake", "Regional mean correction of the IPE", "estimated time-forward from earlier events of the region, then standard CRC",
     "hold", "CEUS 0.093, West 0.055", "na", "not part of this variant"),
    ("Earthquake", "Calibration only on events from 2007 on", "the first nine events of each region are deferred",
     "fail", "CEUS 0.233", "hold", "West 0.055 (main 0.057), CEUS 0.008"),
]


def robust_grid():
    """Table O6.1 as a verdict grid: one row per variant, a coloured verdict and its key numbers per rule."""
    badge = {"fail": '<span class="vb fail">✗ fails</span>', "hold": '<span class="vb hold">✓ holds</span>', "na": '<span class="vb na">–</span>'}
    rows, last = [], None
    for c, a, b, sv, st, gv, gt in ROBUST:
        if c != last:
            rows.append(f'<tr class="vcase"><th colspan="3" scope="rowgroup">{c}</th></tr>')
            last = c
        rows.append(f'<tr><th scope="row"><span class="vn">{html.escape(a)}</span><span class="vd">{html.escape(b)}</span></th>'
                    f'<td>{badge[sv]}<span class="vd">{html.escape(st)}</span></td><td>{badge[gv]}<span class="vd">{html.escape(gt)}</span></td></tr>')
    return ('<figure class="tbl" data-table="t_o6"><figcaption><span class="lab">Table O6.1.</span> Standard CRC still fails, and GeoCRC still holds, '
            "under other data and modelling choices; in the earthquake case a regional bias correction also lets standard CRC hold. Fails: at least one "
            "region significantly above α (one-sided t test, Holm-adjusted); holds: none; –, not computed or not part of the variant. α as in the main "
            "text unless stated.</figcaption><div class=\"scroll\"><table class=\"verdict\"><thead><tr class=\"hd\"><th scope=\"col\">Variant</th>"
            '<th scope="col">Standard CRC</th><th scope="col">GeoCRC</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
            '<button type="button" class="dl" data-table="t_o6">Download CSV</button></figure>')


def swatch(kind, c, fill="#ffffff", dash=None, w=1.6, marker=None):
    """Inline SVG legend symbol: a line with an optional marker, as the legend handles of the v1 figures."""
    m = ""
    if marker == "square":
        m = f'<rect x="10" y="3" width="8" height="8" fill="{fill}" stroke="{c}" stroke-width="1.2"/>'
    elif marker == "circle":
        m = f'<circle cx="14" cy="7" r="4" fill="{fill}" stroke="{c}" stroke-width="1.2"/>'
    elif marker == "triangle-up":
        m = f'<path d="M14 2.5 L18.5 10.5 L9.5 10.5 Z" fill="{fill}" stroke="{c}" stroke-width="1.2"/>'
    elif marker == "diamond":
        m = f'<path d="M14 2 L19 7 L14 12 L9 7 Z" fill="{fill}" stroke="{c}" stroke-width="1.2"/>'
    elif marker == "ring":
        return f'<svg width="28" height="14" aria-hidden="true"><circle cx="14" cy="7" r="5.5" fill="none" stroke="{c}" stroke-width="1.3"/></svg>'
    elif marker == "x":
        return f'<svg width="28" height="14" aria-hidden="true"><path d="M10 3 L18 11 M18 3 L10 11" stroke="{c}" stroke-width="2"/></svg>'
    elif marker == "dot":
        return f'<svg width="28" height="14" aria-hidden="true"><circle cx="14" cy="7" r="4.5" fill="{fill}" stroke="{c}" stroke-width="1"/></svg>'
    elif marker == "box":
        return f'<svg width="28" height="14" aria-hidden="true"><rect x="6" y="2" width="16" height="10" fill="{fill}" stroke="{c}" stroke-width="1"/></svg>'
    da = f' stroke-dasharray="{dash}"' if dash else ""
    line = "" if kind == "marker" else f'<line x1="1" y1="7" x2="27" y2="7" stroke="{c}" stroke-width="{w}"{da}/>'
    return f'<svg width="28" height="14" aria-hidden="true">{line}{m}</svg>'


def legend(group, items, toggle=True):
    """Shared figure legend; series items toggle (click) and highlight (hover) that series in every panel of the figure."""
    out = []
    for series, sw_, label in items:
        if toggle and series:
            out.append(f'<button type="button" class="lg" data-group="{group}" data-series="{html.escape(series)}" aria-pressed="true">{sw_}<span>{label}</span></button>')
        else:
            out.append(f'<span class="lg static">{sw_}<span>{label}</span></span>')
    return f'<div class="legend" role="group" aria-label="legend">{"".join(out)}</div>'


def rule_items(case, keys, ring=False):
    it = [(LAB[case][k], swatch("line", STY[k]["c"], STY[k]["fill"], None, STY[k]["w"], STY[k]["shape"]), LAB[case][k]) for k in keys]
    if ring:
        it.append((None, swatch("marker", BAD, marker="ring"), "significantly above α (Holm)"))
    return it


def panel(letter, title, cid, group=None, extra=""):
    g = f' data-group="{group}"' if group else ""
    head = f'<div class="ph"><b>{letter}</b> {title}</div>' if letter else (f'<div class="ph">{title}</div>' if title else "")
    return f'<div class="panel">{head}<div class="chart" id="{cid}"{g} role="img" aria-label="{html.escape(re.sub("<[^>]+>", "", title))}"></div>{extra}</div>'


def figure(label, caption, inner, cls="row4"):
    return f'<figure class="fig"><div class="panels {cls}">{inner}</div><figcaption><span class="lab">{label}.</span> {caption}</figcaption></figure>'


def table_block(tid, label, caption):
    return (f'<figure class="tbl" data-table="{tid}"><figcaption><span class="lab">{label}.</span> {caption}</figcaption>'
            f'<div class="scroll"><table id="{tid}"></table></div><button type="button" class="dl" data-table="{tid}">Download CSV</button></figure>')


def tabs(group, items):
    """Case tabs: items = [(key, label, html)]."""
    btn = "".join(f'<button type="button" role="tab" data-tabs="{group}" data-tab="{k}" aria-selected="{"true" if i == 0 else "false"}">{lab}</button>'
                  for i, (k, lab, _) in enumerate(items))
    pan = "".join(f'<div class="tabpanel" data-tabs="{group}" data-tab="{k}"{"" if i == 0 else " hidden"}>{h}</div>' for i, (k, _, h) in enumerate(items))
    return f'<div class="tabs" role="tablist">{btn}</div>{pan}'


def alpha_control(group, values, default):
    b = "".join(f'<button type="button" data-v="{v}" aria-pressed="{"true" if abs(v - default) < 1e-9 else "false"}">{v:g}</button>' for v in values)
    return f'<div class="seg" data-alpha="{group}" role="group" aria-label="tolerance α"><span class="seglab">tolerance α</span>{b}</div>'


# ------------------------------------------------------------------------- animation of the method (flood case, home page)
def method_data(M, flood_key):
    """Datasets of the animation (online_method_steps.method_steps). Loss curves travel as arrays over the lambda grid
    (lambda = 0, alert every day, is left out of the log axis) and are flattened in the page."""
    grid = M["grid"][1:]
    nat_lam = M["national"]["lam"]
    no = dict(zip(flood_key.name, flood_key.no))
    reg = sorted(M["regions"].values(), key=lambda g: no[g["name"]])
    d = {"m_grid": [dict(i=i + 1, lam=v) for i, v in enumerate(grid)],
         "m_nat": [dict(year=y, loss=c[1:]) for y, c in M["national"]["curves"].items()],
         "m_natr": [dict(lam=l, R=v) for l, v in zip(grid, M["national"]["R"][1:])],
         "m_regcur": [dict(series=g["name"], year=y, loss=c[1:]) for g in reg for y, c in g["curves"].items()],
         "m_regr": [dict(series=g["name"], year=0, loss=g["R"][1:]) for g in reg],
         "m_reg": [dict(series=g["name"], no=no[g["name"]], lam=g["lam"], lam_std=nat_lam, n_past=g["n_past"], loss_std=r(g["loss_std"]),
                        loss_geo=r(g["loss_geo"]), days_std=r(g["days_std"]), days_geo=r(g["days_geo"]), fail_std=g["fail_std"],
                        fail_geo=g["fail_geo"]) for g in reg]}
    d["stage"] = stage(M, DATA, NA_ALBERS)
    d["problem"] = problem(M, DATA)
    d["stage"].update(alpha=M["alpha"], lam_std=M["national"]["lam"], year=M["year"], fail_std=M["summary"]["fail_std"],
                      loss_std=M["summary"]["loss_std"], loss_geo=M["summary"]["loss_geo"],
                      days_std=M["summary"]["days_std"], days_geo=M["summary"]["days_geo"])
    return d


def problem_figure(Q, M):
    """The opening animation (PROB_JS): the research problem in five scenes, one headline each, with a button per scene."""
    F = max(Q["floods"], key=lambda f: f["peak"])                            # the story flood; the decision is the evening before it
    t = dt.date.fromisoformat(Q["start"]) + dt.timedelta(days=F["i"] - 1)
    rg = next(g for g in M["regions"].values() if g["name"] == Q["region"])
    pct = lambda v: f"{int(100 * v + 0.5 + 1e-9)}%"                         # half up, as Math.round in the page (0.685 -> 69%)
    scenes = "".join(f'<button type="button" class="scn" data-s="{i}"><b>{i + 1}</b> {t_}</button>' for i, t_ in enumerate(
        ("Deciding from a forecast", "An imperfect model", "Risk control", "Uneven across space", "GeoCRC")))
    label = (f"Animation in five scenes. One: on the evening of {t.day} {t:%B %Y} at the Black River, New Mexico, the AI forecast of the next "
             "three days stays below the flood level, so a simple rule issues no alert. Two: the next day the flood came without warning; trusted "
             f"as it is, the forecast missed {pct(Q['raw_pooled'])} of all floods in {Q['years'][0]} to {Q['years'][1]}. Three: risk control lowers "
             f"the alert line until past floods missed stay within a tolerance of {pct(M['alpha'])}; one line for all regions misses "
             f"{pct(M['summary']['loss_std'])} of floods, but here still no alert. Four: that one line misses many floods in some regions, "
             f"{pct(rg['loss_std'])} in the {Q['region']}. Five: GeoCRC sets an alert line for each region from its own past floods; the "
             f"{Q['region']} misses {pct(rg['loss_geo'])} at the price of more alert days, and this flood is warned.")
    return (f'<figure class="fig probfig" id="probfig"><div class="stagewrap"><svg class="stage" role="img" aria-label="{label}"></svg></div>'
            f'<div class="probbar"><button type="button" class="sbtn play">Play</button>{scenes}</div>'
            f'<figcaption class="src">Data: the flood case of the paper, {html.escape(Q["gauge"])} and the 17 HydroBASINS regions, water years '
            f'{Q["years"][0]}–{Q["years"][1]}, tolerance α = {M["alpha"]:g}. Flows are shown on a log scale as multiples of the flood level (observed '
            "flow over the observed 2-year flow; forecast over the model's own 2-year flow), so an alert line sits at its multiplier λ. One line for "
            "all regions: standard CRC.</figcaption></figure>")


def stage_figure(M, caption):
    """The animation of standard CRC and GeoCRC (STAGE_JS) with its controls and key, on the home page."""
    a, lam_std = M["alpha"], M["national"]["lam"]
    key = ('<div class="legend stagekey">'
            '<span class="lg static"><span class="cbar" aria-hidden="true"></span><span>share of the basin\'s floods not warned, 2007–2018: '
            f'0 · α = {a:g} · 1</span></span>'
            + "".join(f'<span class="lg static">{sw}<span>{t}</span></span>' for sw, t in (
                (swatch("marker", "#4D4D4D", "#BDBDBD", marker="dot"), "gauge before a setting is applied"),
                (swatch("line", BAD, w=2), "region significantly above α"),
                (swatch("line", LATER, w=1.2), "one past year"),
                (swatch("line", "#1A1A1A", dash="1.5 2.5", w=1.4), "imagined year: every flood missed"),
                (swatch("line", "#1A1A1A", w=1.8), "calibration risk"),
                (swatch("line", NAT_GREY, dash="5 3", w=1.3), f"standard λ = {lam_std:.2f}"),
                (swatch("line", GEO_BLUE, w=2), "the region's λ"),
                (swatch("line", ALPHA_RED, dash="4 3", w=1.1), f"α = {a:g}"),
                (swatch("marker", "#B3261E", "#F6D5D2", marker="box"), "own history rejects the standard λ"),
                (swatch("marker", GEO_BLUE, "#DCE6F2", marker="box"), "calibrated"))) + "</div>")
    return ('<figure class="fig stagefig" id="stagefig">'
            '<div class="stagebar"><button type="button" class="sbtn play" aria-label="Play">Play</button>'
            '<button type="button" class="sbtn restart">Restart</button>'
            '<input type="range" class="scrub" min="0" max="1000" step="1" value="0" aria-label="Position in the animation">'
            '<span class="steplab">Step 2</span></div>'
            '<p class="stagecap" aria-live="polite"></p>'
            '<div class="stagewrap"><svg class="stage" role="img" aria-label="Animation: the flood gauges leave the standard-CRC map for their regions, '
            'each region sets its own alert multiplier from its past years, and the gauges return to the map with their GeoCRC shares of floods not warned."></svg></div>'
            f'{key}<figcaption>{caption}</figcaption></figure>')


# ------------------------------------------------------------------------------------------------------------- site
TITLE = "GeoCRC: Regionally Risk-controlled Spatial Decision Making for Disaster Management"
CODE_URL = "https://anonymous.4open.science/r/GeoCRC-17D2/"
# the sections of the supplement page: (section id, number, title, nav label, main result). The results are those of
# Supplementary Table S2 of the PDF supplement; the main text cites the sections by number.
SITE = [
    ("O1", "O1", "Data, models and decisions", "Data",
     "Data sources, models, decision grids, losses, costs and periods of each case; the 17 flood regions."),
    ("O2", "O2", "Regional failures at the main-text tolerances", "Failures",
     "Standard CRC fails significantly in three flood regions, two wildfire areas and the CEUS. GeoCRC and the regional plug-in fail in none."),
    ("O3", "O3", "Power of the regional test and chance exceedances", "Power",
     "The test detects only clear excesses. GeoCRC's few regions above α by point estimate are well within chance."),
    ("O4", "O4", "Tolerance sweep and cost at equal protection", "Tolerance",
     "Standard CRC fails at most tolerances; GeoCRC fails at none. At equal protection of the worst region, GeoCRC costs less."),
    ("O5", "O5", "Agency-style rules and model recalibration", "Agency rules",
     "A fire-danger rule, a recalibrated classifier and other flood alert scales leave regions failing under standard CRC, but none under GeoCRC."),
    ("O6", "O6", "Robustness to data and modelling choices", "Robustness",
     "Standard CRC still fails, and GeoCRC still holds, under other basin attributes, flood definitions, wildfire features and calibration periods."),
    ("O7", "O7", "Learned regions, scale and variation within regions", "Regions and scale",
     "Learned regions do not improve on the expert partitions. Coarse audits hide the failures of standard CRC."),
    ("O8", "O8", "Short history: higher cost, same risk", "Short history",
     "A short history raises the cost, not the risk: with three past years, every flood region stays within the tolerance."),
    ("O9", "O9", "No trend in losses over time", "Trend",
     "GeoCRC's losses show no trend over the scored years in any case."),
]
STAGE_DS = ["m_grid", "m_nat", "m_natr", "m_reg", "m_regcur", "m_regr", "stage"]   # datasets of the method animation (STAGE_JS)
PROB_DS = ["m_grid", "problem", "stage"]                                           # datasets of the opening animation (PROB_JS)
HOWTO = ('<details class="howto"><summary>How to read this page</summary>'
         "<p>Hover any mark for its exact values. In figures with a legend, click an entry to hide or show that series, and hover it to highlight "
         "the series in every panel. Every table can be sorted by a click on its header and downloaded as CSV.</p>"
         "<p>A region <i>fails</i> when its mean loss is significantly above the tolerance α: one-sided t test against α, Holm-adjusted across the "
         "regions of a case, at the 5% level. Colours keep one meaning throughout: grey squares, standard CRC; light-blue open triangles, the regional "
         "plug-in; dark-blue circles, GeoCRC; red, above α; blue, below it.</p></details>")
ICON = {"code": '<path d="M5.5 4 1.5 8l4 4M10.5 4l4 4-4 4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>',
        "play": '<path d="M4 2.5v11l9-5.5z" fill="currentColor"/>',
        "bars": '<path d="M2 14h12M4 12V7M8 12V3M12 12V9" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/>',
        "pages": '<path d="M4.5 1.5h5l3 3v10h-8zM9.5 1.5v3h3M2.5 4v11.5h8" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/>'}


def icon(k):
    return f'<svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">{ICON[k]}</svg>'


# the maps of the home page: regions, land behind them, projection, height, the region word, the loss, the cost
RES = {"flood": dict(geo="hgeo_flood", land="hgeo_flood_land", proj=PROJ_NA, h=290, word="regions", where="HydroBASINS regions",
                     miss="share of floods not warned", cost=("", "{:.1f}", " alert days per basin-year"), lab="lab_flood"),
       "wildfire": dict(geo="geo_wildfire", land=None, proj=PROJ_US, h=250, word="areas", where="Geographic Area Coordination Centers",
                        miss="share of large fires not flagged", cost=("", "{:.0%}", " of small fires flagged"), lab="lab_wildfire"),
       "earthquake": dict(geo="geo_nshm", land=None, proj=PROJ_US, h=250, word="regions", where="NSHM ground-motion regions",
                          miss="share of felt-report places underestimated", cost=("a margin of ", "{:.2f}", " MMI units"), lab="lab_quake")}


def home_results(rows, summ, D):
    """Regional results of the home page at the main-text tolerance (Table O2.1, costs of Table O4.1): each region's mean loss
    and failure under standard CRC (ls, fs) and GeoCRC (lg, fg), joined to the region features of Figure O1.1 by name,
    plus the label points of the failing regions (rlab_<case>)."""
    H = {}
    for case, c in CASES.items():
        d = rows[(rows.case == case) & np.isclose(rows.alpha, c["alpha"])]
        std, geo = (d[d.rule == k].set_index("name") for k in ("Standard CRC", "GeoCRC"))
        cost = summ[(summ.case == case) & np.isclose(summ.alpha, c["alpha"])].set_index("rule").cost
        val = {nm: dict(ls=r(std.loss[nm], 4), lg=r(geo.loss[nm], 4), fs=bool(std.fail[nm]), fg=bool(geo.fail[nm])) for nm in std.index}
        feats = D[RES[case]["geo"]]
        assert sorted(f["properties"]["name"] for f in feats) == sorted(val), case
        for f in feats:
            f["properties"].update(val[f["properties"]["name"]])
        # label points (lon, lat) and, for a moved label, the anchor of its leader (alon, alat)
        if case == "earthquake":                                             # region names lead the two big labels ("West|79 events")
            pts = [(x["text"].split("|")[0], x["lon"], x["lat"], None, None) for x in D["lab_quake"] if x["bold"]]
        elif case == "wildfire":                                             # labels sit offshore for the California areas
            pts = [(x["name"], x["tlon"], x["tlat"], *((x["lon"], x["lat"]) if x["leader"] else (None, None))) for x in D["lab_wildfire"]]
        else:                                                                # neighbours in the south: labels moved west and onto the Gulf
            move = {"Rio Grande": (-850e3, -300e3), "Texas Gulf": (700e3, -420e3)}
            pts = []
            for x in D["lab_flood"]:
                q = gpd.GeoSeries(gpd.points_from_xy([x["lon"]], [x["lat"]]), crs=4326).to_crs(NA_ALBERS).iloc[0]
                dx, dy = move.get(x["name"], (0, 0))
                pts.append((x["name"], *to_ll(q.x + dx, q.y + dy, NA_ALBERS), *((x["lon"], x["lat"]) if x["name"] in move else (None, None))))
        D[f"rlab_{case}"] = [dict(name=nm, lon=a, lat=b, alon=c, alat=e, **val[nm]) for nm, a, b, c, e in pts]
        H[case] = dict(n=len(std), fail_std=int(std.fail.sum()), fail_geo=int(geo.fail.sum()), worst_loss=float(std.loss.max()),
                       cost_std=float(cost["Standard CRC"]), cost_geo=float(cost["GeoCRC"]))
    assert [round(100 * H[k]["worst_loss"]) for k in CASES] == [69, 36, 32]   # the worst regions quoted in the abstract
    return H


def result_map(case):
    """One case: regions coloured by their mean loss under the rule of the switch (signal `rule`: std or geo), on a diverging
    scale centred at alpha and saturated at 2 alpha; red outline and label, significantly above alpha."""
    a, R = CASES[case]["alpha"], RES[case]
    pick = [{"calculate": "rule == 'geo' ? datum.properties.lg : datum.properties.ls", "as": "loss"},
            {"calculate": "rule == 'geo' ? datum.properties.fg : datum.properties.fs", "as": "fail"}]
    verdict = {"calculate": f"datum.fail ? 'significantly above α' : datum.loss > {a} ? 'above α, not significant' : 'within α'", "as": "verdict"}
    tip = [{"field": "properties.name", "title": R["word"][:-1]}, {"field": "loss", "format": ".2f", "title": R["miss"]}, {"field": "verdict", "title": f"α = {a:g}"}]
    lab = [{"calculate": "rule == 'geo' ? datum.lg : datum.ls", "as": "loss"}, {"calculate": "rule == 'geo' ? datum.fg : datum.fs", "as": "fail"},
           {"filter": "datum.fail"}, {"calculate": "datum.name + '|' + format(datum.loss, '.2f')", "as": "t"}]
    txt = {"longitude": {"field": "lon", "type": "quantitative"}, "latitude": {"field": "lat", "type": "quantitative"}, "text": {"field": "t"}}
    tm = {"type": "text", "fontSize": 11.5, "fontWeight": "bold", "lineBreak": "|", "lineHeight": 13}
    return unit(R["h"], [
        *([{"data": {"name": R["land"]}, "mark": {"type": "geoshape", "fill": "#F2F2F2", "stroke": "#ffffff", "strokeWidth": 0.5}}] if R["land"] else []),
        {"data": {"name": R["geo"]}, "transform": pick + [verdict], "mark": {"type": "geoshape", "stroke": "#ffffff", "strokeWidth": 0.8},
         "encoding": {"fill": {"field": "loss", "type": "quantitative", "legend": None,
                               "scale": {"domain": [0, a, 2 * a], "range": DIV, "clamp": True}}, "tooltip": tip}},
        {"data": {"name": R["geo"]}, "transform": pick + [{"filter": "datum.fail"}],
         "mark": {"type": "geoshape", "filled": False, "stroke": BAD, "strokeWidth": 2.2}},
        {"data": {"name": f"rlab_{case}"}, "transform": lab + [{"filter": "datum.alon != null"}], "mark": {"type": "rule", "color": BAD, "strokeWidth": 0.9},
         "encoding": {"longitude": {"field": "alon", "type": "quantitative"}, "latitude": {"field": "alat", "type": "quantitative"},
                      "longitude2": {"field": "lon"}, "latitude2": {"field": "lat"}}},
        {"data": {"name": f"rlab_{case}"}, "transform": lab, "mark": {**tm, "stroke": "#ffffff", "strokeWidth": 3, "strokeJoin": "round"}, "encoding": txt},
        {"data": {"name": f"rlab_{case}"}, "transform": lab, "mark": {**tm, "color": BAD}, "encoding": txt}],
        projection=R["proj"], params=[{"name": "rule", "value": "std"}])


def home_text(M, H, n_g, Q):
    a, n_reg = M["alpha"], len(M["regions"])
    cap = (f"Flood alerts at the tolerance α = {a:g}. Standard CRC sets one alert multiplier λ for all {n_reg} regions from their pooled past years. "
           f"GeoCRC sets one λ per region from that region's own past years. Dots, the {n_g:,} gauges, coloured by the share of their floods not "
           "warned in 2007–2018; red, regions significantly above α. Play the animation or drag the slider.")
    rv = lambda std, geo, bad_std=False, bad_geo=False: (f'<b class="rv{" bad" if bad_std else ""}" data-g="res" data-std="{std}" data-geo="{geo}" '
                                                         f'data-std-bad="{int(bad_std)}" data-geo-bad="{int(bad_geo)}">{std}</b>')
    cards = []
    for case, c in CASES.items():
        h, R, al = H[case], RES[case], c["alpha"]
        pre, fm, post = R["cost"]
        key = (f'<div class="ckey"><span class="ckl">{R["miss"]}</span><span class="cgr" aria-hidden="true"></span>'
               f'<span class="ckt"><span>0</span><span>α = {al:g}</span><span>≥ {2 * al:g}</span></span></div>')
        cards.append(f'<article class="mapcard"><h3>{c["title"]}</h3><p class="meta">{h["n"]} {R["where"]} · α = {al:g}</p>'
                     f'<p class="count">{rv(h["fail_std"], h["fail_geo"], h["fail_std"] > 0, h["fail_geo"] > 0)} of {h["n"]} {R["word"]} '
                     f'significantly above α</p>'
                     f'<div class="chart resmap" id="r_{case}" data-group="res" role="img" aria-label="{c["title"]}: regional results"></div>{key}'
                     f'<p class="cost">Cost: {pre}{rv(fm.format(h["cost_std"]), fm.format(h["cost_geo"]))}{post}</p></article>')
    links = "".join(f'<a class="pill" href="{u}">{icon(i)}<span>{t}</span></a>' for u, i, t in (
        (CODE_URL, "code", "Code"), ("#method", "play", "Method"), ("#results", "bars", "Results"), ("supplement.html", "pages", "Supplement")))
    scards = "".join(f'<a class="scard" href="supplement.html#{sid}"><span class="sbadge">{n or "M"}</span><span class="stitle">{t}</span>'
                     f'<span class="sres">{res}</span></a>' for sid, n, t, _, res in SITE)
    return f"""
<header class="hero">
<p class="kicker">Manuscript under double-anonymous review</p>
<h1 class="ptitle">{TITLE}</h1>
<p class="authors">Anonymous authors</p>
<div class="links">{links}</div>
</header>
<section class="teaser" id="problem">{problem_figure(Q, M)}</section>
<section class="band"><h2>Summary</h2>
<p>GeoAI models now inform disaster decisions, such as when to warn, where to send crews and what to inspect first. Their errors vary across space.
One calibration for a whole territory can therefore meet its tolerance on average while whole regions fail. GeoCRC calibrates each decision within
each region, from that region's past events only. It keeps every region near the tolerance that decision makers set, reports the cost, and defers to
experts where the history is too short.</p></section>
<section id="method"><h2>How GeoCRC sets a regional alert level</h2>{stage_figure(M, cap)}</section>
<section id="results"><h2>Regional results</h2>
<p class="sub">Each region is coloured by its mean loss over the scored years: blue within the tolerance α, red above it. A red outline marks a region
significantly above α. The maps switch between the two rules.</p>
<div class="rulebar" data-rulebar="res" role="group" aria-label="Rule shown on the maps">
<button type="button" class="rbtn" data-v="std" aria-pressed="true">{swatch("marker", NAT_GREY, NAT_GREY, marker="square")}<span><b>Standard CRC</b><small>one setting for all regions</small></span></button>
<button type="button" class="rbtn" data-v="geo" aria-pressed="false">{swatch("marker", GEO_BLUE, GEO_BLUE, marker="circle")}<span><b>GeoCRC</b><small>one setting per region</small></span></button>
<button type="button" class="sbtn auto">Pause</button>
</div>
<div class="cards3">{"".join(cards)}</div>
<p class="note">Main-text tolerances; scored years 2007–2018 (flood), 2015–2024 (wildfire) and 2007–2024 (earthquake). Significance: one-sided t test
against α, Holm-adjusted across the regions of a case, at the 5% level. Cost: mean over the scored units. Details in
<a href="supplement.html#O2">O2</a> and <a href="supplement.html#O4">O4</a>.</p>
</section>
<section id="supplement"><h2>Online supplement</h2>
<p class="sub">Further results that do not fit the PDF supplement, with interactive figures and downloadable tables. The main text cites them as
Online Supplement O1 to O9.</p>
<div class="sgrid">{scards}</div>
</section>
"""


def supplement_page(secs):
    """The supplement page: top bar with a section menu that follows the reader, then every section in order."""
    for sid, n, title, _, _ in SITE:
        h2 = re.search(r"<h2>(.*?)</h2>", secs[sid]).group(1)
        assert re.sub("<[^>]+>", "", h2).strip() == f"{n} {title}".strip(), (sid, h2)
    nav = "".join(f'<a href="#{sid}">{(n + " ") if n else ""}{lab}</a>' for sid, n, _, lab, _ in SITE)
    top = (f'<div class="topwrap"><header class="bar"><a class="brand" href="index.html">GeoCRC</a><span class="bsub">Online supplement</span>'
           f'<a class="bhome" href="index.html">← Home</a></header><nav class="secnav" aria-label="Sections">{nav}</nav></div>')
    body = ('<header class="shead"><h1 class="stitle1">Online supplement</h1>'
            '<p class="lede">Further results of the manuscript that do not fit the PDF supplement. The main text cites them by section number, as '
            'Online Supplement O1 to O9. The PDF supplement gives the regional guarantee with its proofs (Section S1) and the settings and regions '
            f'of the three cases (Section S2).</p>{HOWTO}</header>'
            + "".join(f'<section id="{sid}">{secs[sid]}</section>' for sid, *_ in SITE))
    return top, body


def site_page(title, desc, cls, top, body, payload, charts):
    scripts = "".join(f'<script src="{CDN}{x}"></script>' for x in LIBS) if charts else ""
    js = (JS + (PROB_JS if 'id="probfig"' in body else "") + (STAGE_JS if 'id="stagefig"' in body else "")
          + (NAV_JS if 'class="secnav"' in top else ""))
    return (PAGE.replace("%%TITLE%%", html.escape(title)).replace("%%DESC%%", html.escape(desc)).replace("%%CLASS%%", cls)
            .replace("%%SCRIPTS%%", scripts).replace("%%CSS%%", CSS).replace("%%TOP%%", top).replace("%%BODY%%", body)
            .replace("%%DATE%%", dt.date.today().isoformat())
            .replace("%%PAYLOAD%%", json.dumps(payload, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/"))
            .replace("%%JS%%", js))


# ------------------------------------------------------------------------------------------------------------ build
def main():
    bibkeys = ["kratzert2023caravan", "addor2017camels", "arsenault2020hysets", "munozsabater2021era5land", "lehner2013global", "kratzert2019towards",
               "nearing2022data", "short2026fpafod", "abatzoglou2013development", "nifc2024gacc", "chen2016xgboost", "wald1999utilization",
               "gardner1974sequence", "frankel1996national", "petersen2020update", "atkinson2007did", "bradshaw1984nfdrs", "schlobohm2002nfdrs",
               "nearing2024global", "anselin1990spatial"]
    bib = parse_bib(bibkeys)
    D, flood_key = regions_map()
    M = method_steps()
    D.update(method_data(M, flood_key))
    D.update(tolerance_data())
    D["basins"] = basin_data()
    sh, xlim = short_history_data()
    D.update(sh)
    rows, summ = sweep()
    for case in CASES:
        D[f"sweep_{case}"] = records(rows[rows.case == case].drop(columns="case"))
    fr = frontier()
    D["frontier"] = records(fr)
    P = pd.read_csv(HERE / "power_mde.csv", dtype={"region": str})
    names = {**FLOOD, **FIRE}
    P["name"] = P.region.map(lambda g: names.get(g, g))
    D["power"] = [dict(case=x.case, name=x.name, series=lv, excess=r(v), n=int(x.n), sd=r(x.sd_used), sim=r(x.sim_power_at_mde))
                  for x in P.itertuples() for lv, v in (("Holm-adjusted", x.mde_holm), ("Unadjusted", x.mde_unadjusted))]
    D["power_wide"] = [dict(case=x.case, name=x.name, holm=r(x.mde_holm), unadj=r(x.mde_unadjusted)) for x in P.itertuples()]
    X9 = pd.read_csv(HERE / "x9_chance_count.csv")
    D["chance"] = [dict(label=f"{x.case}, {x.regions} {'regions' if x.case == 'Flood' else 'areas'}, α = {x.alpha:g}", median=r(x.null_median),
                        q05=r(x.null_q05), q95=r(x.null_q95), observed=int(x.observed_above)) for x in X9.itertuples()]
    wf, fl, eq = realism()
    assert [round(x["noninf"], 2) for x in wf if x["noninf"]] == [0.11] and wf[5]["row"] == "ERC score · GeoCRC"
    D.update(realism_wildfire=wf, realism_flood=fl, realism_earthquake=eq)
    Z = pd.read_csv(EXP3 / "x5_maup_table.csv")
    lab = {"standard CRC": "Standard CRC", "GeoCRC at L2": "GeoCRC, level 2 (8)", "GeoCRC at L3": "GeoCRC, level 3 (17; main)", "GeoCRC at L4": "GeoCRC, level 4 (48)"}
    aud = {"L2": "Level 2 (8)", "L3": "Level 3 (17)", "L4": "Level 4 (48)"}
    zlab = {"standard CRC": "Standard CRC: one λ for all basins", "GeoCRC at L2": "GeoCRC: one λ per region of level 2 (8 regions)",
            "GeoCRC at L3": "GeoCRC: one λ per region of level 3 (17; main)", "GeoCRC at L4": "GeoCRC: one λ per region of level 4 (48)"}
    D["zoning"] = [dict(cal=lab[x.rule], series=zlab[x.rule], audit=aud[x.audit_level], nreg=int(x.audit_regions), above=int(x.above_point),
                        share=r(x.above_point / x.audit_regions), fail=int(x.above_holm), worst=r(x.worst)) for x in Z.itertuples()]
    BR = pd.read_csv(EXP3 / "x8_basin_miss_regions.csv", dtype={"region": str}).sort_values("share_above", ascending=False)
    SH = pd.read_csv(EXP3 / "x6_short_history.csv", dtype={"k": str})
    TT = pd.read_csv(HERE / "x11_time_trend.csv")
    D["trend"] = [dict(case=x.case, series=x.rule[0].upper() + x.rule[1:], row=f"{x.case} · {x.rule[0].upper() + x.rule[1:]}", years=x.years.replace("-", "–"),
                       units=int(x.units), early=r(x.early), late=r(x.late), slope=r(x.slope_per_year, 6), p=r(x.p_perm)) for x in TT.itertuples()]

    S = {}
    S["f1a"], S["f1b"], S["f1c"] = fig_regions()
    S["f4fl_a"], S["f4fl_b"], S["f4fl_c"], S["f4fl_d"] = fig_tolerance_flood()
    S["f4wf_a"], S["f4wf_b"], S["f4wf_c"], S["f4wf_d"] = fig_tolerance_wildfire()
    S["f4eq_a"], S["f4eq_b"], S["f4eq_c"], S["f4eq_d"] = fig_tolerance_quake()
    S["f7_basins"] = fig_basins()
    S["f8a"], S["f8b"], S["f8c"], S["f8d"] = fig_short_history(xlim)
    order = {case: rows[(rows.case == case) & np.isclose(rows.alpha, c["alpha"]) & (rows.rule == "Standard CRC")].sort_values("loss", ascending=False).name.tolist()
             for case, c in CASES.items()}
    for case in CASES:
        hi = rows[(rows.case == case) & rows.rule.isin(["Standard CRC", "Regional plug-in", "GeoCRC"])].hi.max()
        S[f"c2_{case}"] = regional_dots(case, order[case], min(float(np.ceil(hi * 10) / 10), 1.0))
        S[f"c3_{case}"] = power_chart(case, sorted(P[P.case == case].name))
    S["c3_chance"] = chance_chart()
    for case, yt, fm in (("flood", "alert days per basin-year", ".0f"), ("wildfire", "share of small fires flagged", ".2f"), ("earthquake", "margin (MMI)", ".2f")):
        S[f"c4_{case}"] = frontier_chart(case, yt, fm)
    S["c5_wildfire"] = realism_chart("wildfire", [x["row"] for x in wf], 0.25)
    S["c5_flood"] = realism_chart("flood", [x["row"] for x in fl], 0.3)
    S["c5_earthquake"] = realism_chart("earthquake", [x["row"] for x in eq], 0.1)
    S["c7a"], S["c7b"], S["c7c"] = zoning_charts()
    S["c9_trend"] = trend_chart([x["row"] for x in D["trend"]])
    H = home_results(rows, summ, D)
    for case in CASES:
        S[f"r_{case}"] = result_map(case)
    for k, s in S.items():                                                   # datasets each spec needs, attached in the page
        s["_ds"] = sorted(set(re.findall(r'"name": "([a-z0-9_]+)"', json.dumps(s))) & set(D))
        all_ticks(s)
    T = tables(rows, summ, fr, P, X9, wf, fl, eq, Z, BR, SH, TT)
    secs = dict(re.findall(r'<section id="(\w+)">(.*?)</section>', page_text(flood_key), flags=re.S))
    assert list(secs) == [s[0] for s in SITE], list(secs)
    cfg = vega_config()

    def payload(body):
        """Only the specs, datasets and tables that this page shows."""
        charts = re.findall(r'class="chart[^"]*" id="([^"]+)"', body)
        ds = ({n for c in charts for n in S[c]["_ds"]} | (set(STAGE_DS) if 'id="stagefig"' in body else set())
              | (set(PROB_DS) if 'id="probfig"' in body else set()))
        tids = sorted(set(re.findall(r'data-table="([^"]+)"', body)) & set(T))
        return charts, {"data": {k: D[k] for k in sorted(ds)}, "specs": {c: S[c] for c in charts}, "tables": {t: T[t] for t in tids}, "config": cfg}

    site = {}
    body = home_text(M, H, len(D["stage"]["gauges"]), D["problem"])
    charts, pl = payload(body)
    assert charts == [f"r_{case}" for case in CASES], charts
    site["index.html"] = site_page(f"GeoCRC | {TITLE.split(': ', 1)[1]}", "Project page and online supplement of the GeoCRC manuscript: "
                                   "regional risk control of decisions taken from GeoAI models.", "home", "", body, pl, charts)
    top, body = supplement_page(secs)
    body = add_citations(body, bib)
    used = [k for k in bib if f"#ref-{k}" in body]
    refs = sorted(used, key=lambda k: (last(authors(bib[k][1])[0]).lower(), bib[k][1].get("year", "")))
    body += f'<section id="references"><h2>References</h2><ol class="refs">{"".join(f"<li id=ref-{k}>{ref_line(bib[k])}</li>" for k in refs)}</ol></section>'
    charts, pl = payload(body)
    assert len(charts) + len(CASES) == len(S) and set(pl["tables"]) == set(T)
    site["supplement.html"] = site_page("GeoCRC online supplement", "Online supplement of the GeoCRC manuscript: data descriptions and further "
                                        "results, with interactive figures and tables.", "supp", top, body, pl, charts)
    for out in OUT_DIRS:
        out.mkdir(parents=True, exist_ok=True)
        for f, page in site.items():
            (out / f).write_text(page)
    (OUT_DIRS[1] / ".nojekyll").touch()
    for f, page in site.items():
        print(f"  {f:12s} {len(page.encode()) / 1e6:.2f} MB")
    print(f"wrote {len(site)} pages to {', '.join(str(o.relative_to(ROOT)) for o in OUT_DIRS)}: {len(S)} charts, {len(T)} tables, {len(refs)} references")


def vega_config():
    font = "Aptos, 'Segoe UI', system-ui, -apple-system, 'Helvetica Neue', Arial, sans-serif"
    return {"font": font, "background": "#ffffff", "view": {"stroke": None}, "padding": {"left": 2, "right": 6, "top": 6, "bottom": 2},
            "axis": {"labelFontSize": 11, "titleFontSize": 12, "titleFontWeight": "normal", "labelColor": "#333333", "titleColor": "#1F1F1F",
                     "domainColor": "#1F1F1F", "tickColor": "#1F1F1F", "gridColor": "#EDEDED", "titlePadding": 6, "labelFlush": False},
            "axisY": {"titleAngle": 270}, "legend": {"labelFontSize": 11, "titleFontSize": 11, "titleFontWeight": "normal", "labelColor": "#333333",
                                                     "titleColor": "#1F1F1F", "titleLimit": 260},
            "text": {"font": font}, "point": {"opacity": 1}, "mark": {"tooltip": None}}


# ------------------------------------------------------------------------------------------------------------- text
def page_text(flood_key):
    """The page: section text ported from the v1 supplement, with the figures and tables placed in it."""
    keyrows = "".join(f'<li><b>{n}</b> {html.escape(nm)}</li>' for n, nm in zip(flood_key.no, flood_key.name))
    regions = figure("Figure O1.1", "The regions of the three case studies. <b>(a)</b> Flood: the 17 HydroBASINS level-3 regions with at least ten study basins, numbered "
                     "from west to east as in Table O1.1; dots, the 1,207 study gauges; grey, land outside the study regions. <b>(b)</b> Wildfire: the nine "
                     "Geographic Area Coordination Centers of the conterminous United States, with the number of large fires (≥100 acres) discovered in "
                     "2015–2024. <b>(c)</b> Earthquake: the western (West) and central-eastern (CEUS) ground-motion regions of the US National Seismic Hazard "
                     "Model, separated by its 1996–2018 boundary (dashed). Circles, the 138 mainshocks of magnitude 4.5 or more in 2000–2024, sized by "
                     "magnitude; open, calibration only (2000–2006); filled, scored (2007–2024); red crosses, the four CEUS events that GeoCRC defers because "
                     "they have fewer than nine earlier CEUS events. Projections: North America Albers equal-area (a), CONUS Albers equal-area, EPSG:5070 (b, c). "
                     "Hover a region or an event for its details. The same map is Supplementary Figure S1 of the PDF supplement.",
                     '<div class="col">' + panel("a", "Flood: 17 HydroBASINS regions", "f1a", extra=f'<ol class="key">{keyrows}</ol>') + '</div>'
                     '<div class="col">' + panel("b", "Wildfire: 9 Geographic Area Coordination Centers", "f1b") +
                     panel("c", "Earthquake: two NSHM ground-motion regions", "f1c",
                           extra=legend("f1", [(None, swatch("marker", "#333333", marker="dot"), "calibration only (2000–2006)"),
                                               (None, swatch("marker", "#ffffff", "#333333", marker="dot"), "scored (2007–2024)"),
                                               (None, swatch("marker", "#B3261E", marker="x"), "deferred")], toggle=False)) + '</div>', cls="map3")

    def tol(case, key, cap, a_title, extra_a=""):
        keys = ["national", "plugin", "bias", "geo"] if case == "earthquake" else ["national", "plugin", "geo"]
        heads = {"flood": ("λ over time", "All regions", "Regions above α", "The cost"),
                 "wildfire": ("Cut-off over time", "All areas", "Areas above α", "The cost"),
                 "earthquake": ("Margin over time", "CEUS: risk against α", "West: risk against α", "The cost in the CEUS")}[case]
        inner = "".join(panel(L, h, f"{key}_{L}", key, extra_a if L == "a" else "") for L, h in zip("abcd", heads))
        return figure(a_title, cap, inner).replace(
            '<figcaption>', legend(key, rule_items(case, keys, ring=case == "earthquake")) + '<figcaption>', 1)

    fl_cap = ("Flood case across tolerances. <b>(a)</b> The alert multiplier λ of each region over the scored water years at α = 0.3; coloured and named, the "
              "three regions of Figure 4 of the main text; light grey, the other regions (hover to highlight one); dashed grey, the single λ of standard CRC. "
              "<b>(b)</b> Share of floods not warned, as a mean over the scored region-years with floods, against the tolerance α for standard CRC, the regional "
              "plug-in (mean past loss ≤ α, no CRC correction) and GeoCRC; dashed, risk = α. <b>(c)</b> Number of regions (of 17) significantly above α "
              "(one-sided t test, Holm correction across regions). <b>(d)</b> Days on alert per basin-year against α. Click a legend entry to hide or show a "
              "rule; hover it to highlight the rule in every panel.")
    wf_cap = ("Wildfire case across tolerances. <b>(a)</b> Each GACC's cut-off over the scored years at α = 0.25 (log scale); coloured and named, the three "
              "areas of Figure 5 of the main text; light grey, the other areas; dashed grey, the cut-off of standard CRC. <b>(b)</b> Share of large fires not "
              "flagged, as a mean over the scored GACC-years, against the tolerance α for standard CRC, the regional plug-in and GeoCRC; dashed, risk = α. "
              "Standard CRC controls the national share of large fires missed each year, so this mean can exceed α. <b>(c)</b> Number of GACCs (of nine) "
              "significantly above α (one-sided t test, Holm correction). <b>(d)</b> Share of small fires flagged against α.")
    eq_cap = ("Earthquake case across tolerances, with a regional bias correction. <b>(a)</b> Each region's GeoCRC margin over the scored events at α = 0.1 "
              "(coloured as in Figure 6 of the main text; crosses, CEUS events deferred) and the margin of standard CRC (dashed grey). <b>(b, c)</b> Share of "
              "felt-report places above the issued intensity against the tolerance α in the CEUS and the West for standard CRC, the regional plug-in, a "
              "regional bias correction (the model shifted by the region's mean past residual) followed by standard CRC, and GeoCRC; red rings, "
              "significantly above α (Holm). <b>(d)</b> Area issued MMI VI or more per CEUS event against α.")
    wf_a_key = legend("f4wf_key", [(None, swatch("line", "#D5D5D5", w=1.2), "GeoCRC, other areas"),
                                   (None, swatch("line", NAT_GREY, dash="5 3", w=1.8), "standard CRC cut-off")], toggle=False)
    fig_tol = tabs("o4", [("flood", "Flood alerts", tol("flood", "f4fl", fl_cap, "Figure O4.1")),
                          ("wildfire", "Wildfire flags", tol("wildfire", "f4wf", wf_cap, "Figure O4.2", wf_a_key)),
                          ("earthquake", "Earthquake intensity", tol("earthquake", "f4eq", eq_cap, "Figure O4.3"))])
    front_items = [(r, swatch("line", STY[k]["c"], STY[k]["fill"], None, STY[k]["w"], STY[k]["shape"]), r)
                   for r, k in (("Standard CRC", "national"), ("Regional plug-in", "plugin"), ("GeoCRC", "geo"), ("Other rule", "bias"))]
    fig_front = figure("Figure O4.4", "At equal protection of the worst region, GeoCRC costs less than standard CRC. For each rule, the tolerance is swept in "
                       "steps of 0.005. The cost is that of the cheapest swept setting whose worst region's mean loss is at or below the level on the "
                       "horizontal axis; nothing is interpolated. Other rule: a persistence forecast with GeoCRC (flood) and a regional bias correction with standard CRC "
                       "(earthquake). Table O4.2 gives the values at 0.20, at 0.30 and at the tolerance of each case.",
                       panel("a", "Flood alerts", "c4_flood", "c4") + panel("b", "Wildfire flags", "c4_wildfire", "c4") +
                       panel("c", "Earthquake intensity", "c4_earthquake", "c4"), cls="row3").replace("<figcaption>", legend("c4", front_items) + "<figcaption>", 1)
    rule3 = [(r, swatch("line", STY[k]["c"], STY[k]["fill"], None, 1.4, STY[k]["shape"]), r)
             for r, k in (("Standard CRC", "national"), ("Regional plug-in", "plugin"), ("GeoCRC", "geo"))]
    o2 = tabs("o2", [(case, CASES[case]["title"], figure(f"Figure O2.{i + 1}", (
        "Standard CRC fails in some regions of every case; GeoCRC and the regional plug-in fail in none. " if i == 0 else "") +
        f"{CASES[case]['title']}: mean loss per {CASES[case]['word'][:-1]} with its time-clustered 95% interval, under standard CRC, the regional plug-in and "
        f"GeoCRC, at the tolerance chosen above (main text: α = {CASES[case]['alpha']:g}). Red ring, significantly above α (one-sided t test, Holm-adjusted); "
        f"dashed red line, α. Sorted by the loss under standard CRC at the main-text tolerance.",
        alpha_control(f"c2_{case}", [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5], CASES[case]["alpha"]) + panel("", "", f"c2_{case}", f"c2_{case}"), cls="row1")
        .replace("<figcaption>", legend(f"c2_{case}", rule3 + [(None, swatch("marker", BAD, marker="ring"), "significantly above α (Holm)")]) + "<figcaption>", 1))
        for i, case in enumerate(CASES)])
    pow_items = [("Holm-adjusted", swatch("marker", "#262626", "#262626", marker="dot"), "Holm-adjusted level 0.05/K"),
                 ("Unadjusted", swatch("marker", "#262626", "#ffffff", marker="dot"), "unadjusted level 0.05")]
    o3 = tabs("o3", [(case, CASES[case]["title"], figure(f"Figure O3.{i + 1}", f"{CASES[case]['title']}: the smallest excess of a region's mean loss over α "
                                                       "that the one-sided t test detects with 80% power, at the Holm-adjusted level and without adjustment. "
                                                       "Hover a point for the number of units, the standard deviation and the simulated power.",
                                                       panel("", "", f"c3_{case}", f"c3_{case}"), cls="row1").replace("<figcaption>", legend(f"c3_{case}", pow_items) + "<figcaption>", 1))
                     for i, case in enumerate(CASES)])
    chance = figure("Figure O3.4", "GeoCRC's point exceedances are well within chance. The chance counts come from shifting every region's GeoCRC losses to a mean of "
                    "exactly α and resampling the years (10,000 draws). Grey bar, their 90% interval; dark tick, their median; blue dot, the number GeoCRC "
                    "places above α.", panel("", "", "c3_chance"), cls="row1").replace(
        "<figcaption>", legend("c3c", [(None, swatch("marker", "#D9D9D9", "#D9D9D9", marker="box"), "chance, 90% interval"),
                                       (None, '<svg width="28" height="14" aria-hidden="true"><line x1="14" y1="1" x2="14" y2="13" stroke="#3A3A3A" stroke-width="2"/></svg>', "chance, median"),
                                       (None, swatch("marker", GEO_BLUE, GEO_BLUE, marker="dot"), "GeoCRC, observed")], toggle=False) + "<figcaption>", 1)
    rea_items = [("pooled loss", swatch("marker", "#5E5E5E", "#ffffff", marker="dot"), "pooled loss"),
                 ("worst region, fails", swatch("marker", "#ffffff", BAD, marker="dot"), "worst region; at least one region fails"),
                 ("worst region, no failure", swatch("marker", "#ffffff", DIV[0], marker="dot"), "worst region; no region fails")]
    eq_items = [("West", swatch("marker", "#ffffff", REGC["West"], marker="dot"), "West"),
                ("CEUS", '<svg width="28" height="14" aria-hidden="true"><rect x="10" y="3" width="8" height="8" fill="' + REGC["CEUS"] + '"/></svg>', "CEUS")]
    o5 = tabs("o5", [
        ("wildfire", "Wildfire flags", figure("Figure O5.1", "Wildfire, α = 0.25: pooled loss and worst-area loss of each predictor and rule (Table O5.1). Red, "
                                              "at least one area significantly above α; blue, none; dashed red line, α.",
                                              panel("", "", "c5_wildfire", "c5_wildfire"), cls="row1").replace("<figcaption>", legend("c5_wildfire", rea_items) + "<figcaption>", 1)),
        ("flood", "Flood alerts", figure("Figure O5.2", "Flood, α = 0.3: pooled loss and worst-region loss of each alert scale and rule (Table O5.2). Red, at "
                                         "least one region significantly above α; blue, none; dashed red line, α.",
                                         panel("", "", "c5_flood", "c5_flood"), cls="row1").replace("<figcaption>", legend("c5_flood", rea_items) + "<figcaption>", 1)),
        ("earthquake", "Earthquake intensity", figure("Figure O5.3", "Earthquake, α = 0.1: loss in the West and the CEUS for each predictor and rule "
                                                      "(Table O5.3); dashed red line, α.", panel("", "", "c5_earthquake", "c5_earthquake"), cls="row1")
         .replace("<figcaption>", legend("c5_earthquake", eq_items) + "<figcaption>", 1))])
    basins = figure("Figure O7.2", "Misses vary between the basins of a region. Share of each basin's floods not warned under GeoCRC, water years 2007–2018, "
                    "α = 0.3 (grey at α, red above, blue below; dot size, number of floods, capped at 40). Outlines, the 17 HydroBASINS level-3 regions. Each "
                    "basin receives its region's setting of each year. Most basins saw fewer than ten floods, so the shares are noisy. Hover a region to show "
                    "only its basins, or a basin for its values.", panel("", "", "f7_basins"), cls="row1")
    zoning = figure("Figure O7.1", "Coarse audits hide the failures of standard CRC; GeoCRC fails at no calibration or audit level. Flood case, α = 0.3, "
                    "water years 2007–2018. HydroBASINS nests 8 large regions (level 2), 17 (level 3, the main analysis) and 48 small ones (level 4). Each line "
                    "is one calibration, which sets λ on one of these partitions. The x axis is the partition on which the same basin-year decisions are then "
                    "checked: each region's mean share of floods not warned, tested against α. <b>(a)</b> Regions significantly above α (one-sided t test, "
                    "Holm-adjusted). <b>(b)</b> Share of the audited regions above α by point estimate. <b>(c)</b> The highest regional mean loss; dashed red, "
                    "α. Click a legend entry to hide or show a calibration; hover it to highlight it in every panel. Numbers as in Table O7.1.",
                    panel("a", "Failing regions", "c7a", "c7") + panel("b", "Regions above α", "c7b", "c7") + panel("c", "Worst regional loss", "c7c", "c7"),
                    cls="row3").replace("<figcaption>", legend("c7", [(k, swatch("line", v["c"], v["fill"], None, v["w"], v["shape"]), k)
                                                                       for k, v in ZONE_STY.items()]) + "<figcaption>", 1)
    sh_items = [("pooled", swatch("line", GEO_BLUE, GEO_BLUE, None, 2.0, "circle"), "pooled"),
                ("worst region", swatch("line", GEO_BLUE, "#ffffff", None, 1.4, "circle"), "worst region"),
                ("effective target", swatch("line", LATER, "#ffffff", "3 1.5", 1.4, "circle"), "effective target")]
    short = figure("Figure O8.1", "The price of a short history. <b>(a)</b> Flood case, α = 0.3: share of floods not warned, pooled and in the worst region, "
                   "when each region calibrates GeoCRC on only its last k earlier years with floods; dashed red, α; dashed grey, the mean effective target "
                   "α<sub>n</sub> = α − (1 − α)/n that the past losses must reach. <b>(b)</b> Days on alert per basin-year against k. <b>(c)</b> Earthquake case, "
                   "CEUS under GeoCRC at α = 0.1: loss of each event against the number of earlier CEUS events; dashed grey, the effective target; hatched, "
                   "events deferred below the floor of nine. <b>(d)</b> The margin issued to each CEUS event.",
                   panel("a", "Flood risk", "f8a", "f8", legend("f8", sh_items)) + panel("b", "Flood cost", "f8b") +
                   panel("c", "Earthquake risk, CEUS", "f8c") + panel("d", "Earthquake cost, CEUS", "f8d"))
    trend = figure("Figure O9.1", "Losses show no trend over the scored years, except under standard CRC in the earthquake case. Mean unit loss in the first "
                   "(open) and second (filled) half of the decided units in time; hover for the slope and its permutation p value (Table O9.1).",
                   panel("", "", "c9_trend", "c9"), cls="row1").replace("<figcaption>", legend("c9", [
                       ("Standard CRC", swatch("marker", NAT_GREY, NAT_GREY, marker="square"), "Standard CRC"),
                       ("GeoCRC", swatch("marker", GEO_BLUE, GEO_BLUE, marker="circle"), "GeoCRC"),
                       (None, swatch("marker", "#555555", "#ffffff", marker="dot"), "first half"),
                       (None, swatch("marker", "#555555", "#555555", marker="dot"), "second half")]) + "<figcaption>", 1)

    t = {k: v for k, v in dict(
        o1=table_block("t_o1", "Table O1.1", "The 17 flood regions: HydroBASINS level-3 regions {citep:lehner2013global} that contain at least ten study basins, "
                       "numbered from west to east."),
        o2=table_block("t_o2", "Table O2.1", "Standard CRC fails significantly in some regions of every case; GeoCRC and the regional plug-in fail in none. Mean "
                       "loss per region at the main-text tolerance (flood α = 0.3, wildfire α = 0.25, earthquake α = 0.1), with its time-clustered 95% interval. "
                       "p: the Holm-adjusted one-sided p value of a t test against α. Bold: Holm p &lt; 0.05, the region fails. Regions are sorted by their "
                       "loss under standard CRC."),
        o3=table_block("t_o3", "Table O3.1", "The regional test detects only clear excesses over α. For each region, the table gives the smallest excess of the mean loss over α "
                       "that the one-sided t test detects with 80% power. It is given at the Holm-adjusted level 0.05/K, which applies when a single region "
                       "exceeds α, and without adjustment. n: scored units with a loss under GeoCRC; sd: the larger of the standard deviations of the region's unit losses "
                       "under GeoCRC and under standard CRC. Simulated power: share of 2,000 resampled audits (Holm across all regions) that flag the region "
                       "when its mean loss is α plus the adjusted excess. Regions in alphabetical order."),
        o3b=table_block("t_o3b", "Table O3.2", "Regions above α by chance, against the number GeoCRC places there. Each region's GeoCRC losses are shifted to a mean of exactly α, "
                        "and the years are resampled jointly for all regions (10,000 draws)."),
        o4=table_block("t_o4", "Table O4.1", "Standard CRC fails significantly in at least one region at most tolerances; GeoCRC fails in none. For each "
                       "tolerance α: the number of regions whose mean loss is above α; the number of failing regions, those significantly above α (one-sided t "
                       "test, Holm-adjusted across the regions of a case; bold when not zero); the unit-weighted mean cost; and the shares of GeoCRC's scored "
                       "units that were deferred or non-informative (certified only at the most cautious setting). Cost: alert days per basin-year (flood), "
                       "share of small fires flagged (wildfire), margin in MMI units (earthquake)."),
        o4b=table_block("t_o4b", "Table O4.2", "At equal protection of the worst region, GeoCRC costs less than standard CRC. For each rule, the tolerance is "
                        "swept in steps of 0.005. The cost is that of the cheapest swept setting whose worst region's mean loss is at or below the given "
                        "level; nothing is interpolated. Other rule: a persistence forecast with GeoCRC (flood) and a regional bias correction with "
                        "standard CRC (earthquake). Costs: alert days per basin-year, "
                        "share of all small fires flagged, and mean margin in MMI units."),
        o5a=table_block("t_o5a", "Table O5.1", "Every rule except GeoCRC leaves at least one area failing, including a fire-danger rule and a model recalibrated "
                        "per area. Wildfire case, α = 0.25, GACC-years 2015–2024. Fire-danger rule: a fire is flagged when its day-before Energy Release "
                        "Component (ERC) reaches the given percentile of its area's ERC at the fires of 1992–2001, in the style of NFDRS staffing levels. ERC "
                        "as the score: ERC mapped to [0, 1] by its pooled 1992–2001 distribution. Recalibrated: an isotonic regression per GACC, fitted on the "
                        "area's fires from 2002 to the previous year. Above α: areas above α by point estimate; failing: areas significantly above α "
                        "(one-sided t test, Holm-adjusted; bold when not zero). Spread: standard deviation of the areas' mean losses (permutation p). "
                        "Only GeoCRC with ERC as the score left units non-informative, certified only at the most cautious setting (11% of its units)."),
        o5b=table_block("t_o5b", "Table O5.2", "On every alert scale, standard CRC leaves three regions failing and GeoCRC leaves none. Flood case, α = 0.3, "
                        "region-years 2007–2018. The same LSTM forecast with three alert scales: the model's own 2-year flow (the main rule; as operational "
                        "systems define warning levels), the model's own 5-year flow (log-Pearson III of its 1982–1997 annual maxima) and the observed 2-year "
                        "flow. Columns as in Table O5.1; worst region: the highest regional mean loss; alert days per basin-year."),
        o5c=table_block("t_o5c", "Table O5.3", "GeoCRC keeps both regions below α with every predictor; standard CRC does so only once the equation is "
                        "corrected per region. Earthquake case, α = 0.1, events 2007–2024 (West 79, CEUS 23). The regionally refitted IPE keeps the magnitude "
                        "terms of the California equation and refits its intercept and distance terms by least squares on the felt reports of strictly "
                        "earlier events of the same region (pseudo-depth 14 km West, 17 km CEUS). The regional bias correction adds the mean residual of "
                        "earlier events of the region. Loss: share of felt-report places above the issued intensity (certified events). VI miss: share of "
                        "places that felt MMI VI or more and were issued less, as a mean over the events that each rule decides (all 23 CEUS events for "
                        "standard CRC and margin 0, the 19 certified ones for GeoCRC; the main text compares rules on these 19). People: median per certified "
                        "CEUS event within the area issued MMI ≥ VI."),
        o6=robust_grid(),
        o7=table_block("t_o7", "Table O7.1", "Scale and zoning, flood case (α = 0.3, water years 2007–2018). Rows: the HydroBASINS level at which GeoCRC is "
                       "calibrated. Column groups: the level at which the losses are audited (8, 17 and 48 regions). Above: regions above α by point estimate; "
                       "failing: by the one-sided Holm-adjusted test (bold when not zero); worst: the highest regional mean loss. Alert days per basin-year "
                       "as in the main text. No calibration unit was deferred or non-informative. Level-4 polygons with fewer than ten study basins (256 of "
                       "1,207 basins) are merged within their level-3 region."),
        o7b=table_block("t_o7b", "Table O7.2", "Basins above the tolerance in each flood region under GeoCRC (α = 0.3, water years 2007–2018). The columns give the basins with "
                        "floods and their median number of floods. They also give the share of basins that missed more than 30% of their floods, overall and "
                        "among basins with at least ten floods, and the region's mean loss."),
        o8=table_block("t_o8", "Table O8.1", "Flood case, α = 0.3, when each region calibrates GeoCRC on only its last k earlier years with floods. Columns: past units "
                       "used, mean effective target, pooled and worst-region loss, regions above α and failing, share of non-informative units, and "
                       "alert days per basin-year."),
        o9=table_block("t_o9", "Table O9.1", "Losses over the scored years. Early / late: mean unit loss in the first and second half of the decided units in time. "
                       "Slope: change of the unit loss per year with region fixed effects; p: years permuted within each region (2,000 draws), two-sided. Units "
                       "without a loss are left out.")).items()}

    return f"""
<section id="O1"><h2><span class="sn">O1</span> Data, models and decisions</h2>
<p>Supplementary Table S1 summarises the settings of the three cases. This section gives their data, models and decision rules in detail. Figure O1.1 maps the regions.</p>
{regions}
<h3>Flood alerts</h3>
<p><i>Data.</i> Caravan v1.6 {{citep:kratzert2023caravan}} provides the CAMELS and HYSETS basins of the United States and Canada {{citep:addor2017camels,arsenault2020hysets}}, with ERA5-Land daily forcing {{citep:munozsabater2021era5land}}. Basins of 50 to 5,000 km² were kept if their degree of regulation was below 10% and their streamflow coverage in water years 1982–1997 was at least 80%. This left 1,207 basins (871 in the United States, 336 in Canada), of which 1,205 have a defined 2-year flow. Regions are HydroBASINS v1c level-3 regions {{citep:lehner2013global}} with at least ten study basins (17 regions). Table O1.1 lists them from west to east, and Figure O1.1a maps them.</p>
{t["o1"]}
<p><i>Model.</i> An LSTM of the type of {{citet:kratzert2019towards}} takes 365-day input sequences of ERA5-Land weather, observed streamflow and a missing-data flag up to day t, and static attributes. Following {{citet:nearing2022data}}, the flow input is withheld over a random final stretch in a quarter of the training sequences, so that the model also forecasts when the gauge is silent. The target is the highest daily flow of days t+1 to t+3. The model is trained on water years 1982–1997 only and frozen.</p>
<p><i>Decision and loss.</i> Basin b is alerted on evening t if the forecast is at least λ q<sub>2,b</sub><sup>pred</sup>. Here q<sub>2,b</sub><sup>pred</sup> is the median annual maximum of the model's own forecasts in 1982–1997. The setting runs over 100 log-spaced multipliers from λ = 5 to λ = 0.1 and finally “alert every day” (λ = 0), so the loss is non-decreasing in λ. A flood event begins on a day on which observed flow first exceeds the observed 2-year flow q<sub>2,b</sub><sup>obs</sup> (median annual maximum of 1982–1997). It is warned if an alert was issued on one of the three evenings before it began. The loss of a region-year is the share of its flood events that were not warned. A region-year without floods has no loss (Supplementary Section S1). The cost is the number of days on alert per basin-year, over all region-years.</p>
<p><i>Periods.</i> Calibration units start in water year 1998; the scored water years are 2007–2018 (204 region-years, of which 199 have floods). Standard CRC uses one unit per water year, pooling all basins.</p>
<h3>Wildfire flags</h3>
<p><i>Data.</i> The seventh edition of FPA FOD {{citep:short2026fpafod}} holds 2,644,449 fires in the conterminous United States in 1992–2024, with discovery date, location and final size. A fire is large if it reaches 100 acres. Daily gridMET fire weather {{citep:abatzoglou2013development}} is taken on the day before discovery, so that it is known at discovery. Its variables are energy release component, burning index, 1000-hour fuel moisture, vapour pressure deficit, wind speed and direction. GACCs come from the NIFC boundary layer {{citep:nifc2024gacc}} by spatial join.</p>
<p><i>Model.</i> XGBoost {{citep:chen2016xgboost}} with 300 trees of depth 6 and learning rate 0.1 is trained on 750,214 fires of 1992–2001. Its features are latitude, longitude, day of year and the six weather variables. Reporting agency and land owner are not used (Section <a href="#O6">O6</a>). The AUC is 0.88 in sample and 0.77 for 2002–2024.</p>
<p><i>Decision and loss.</i> A fire is flagged if its probability is at least λ; the grid is dense near λ = 0 so that cut-offs below 0.01 are resolved. The loss of a GACC-year is the share of its large fires not flagged; the cost is the share of small fires flagged. Calibration units start in 2002; the scored years are 2015–2024 (90 GACC-years).</p>
<h3>Earthquake intensity</h3>
<p><i>Data.</i> All ComCat events of magnitude 4.5 or more in 2000–2024 with “Did You Feel It?” data in the conterminous United States are used {{citep:wald1999utilization}}. Felt reports are aggregated in 1 km boxes on US land with at least three responses, and an event needs at least 30 such boxes. Aftershocks are removed by Gardner–Knopoff windows {{citep:gardner1974sequence}}, which leaves 138 mainshocks. Regions are the western and central-eastern domains of the US National Seismic Hazard Model, separated by the 1996–2018 boundary {{citep:frankel1996national,petersen2020update}}. An event belongs to the region of its epicentre.</p>
<p><i>Model.</i> The intensity prediction equation of {{citet:atkinson2007did}} is used with its California coefficients, as implemented. It is evaluated at epicentral distance with depth term h = 14 km, for every event in the conterminous United States.</p>
<p><i>Decision and loss.</i> Each place is issued IPE + λ, with λ on a grid of 0 to 4 MMI units in steps of 0.01. The loss of an event is the share of its boxes whose community intensity exceeds the issued intensity. The cost is the area within which the issued intensity reaches MMI VI. Calibration units start in 2000; the scored events are those of 2007–2024 (79 western and 23 central-eastern events), starting after the publication of the equation.</p>
</section>

<section id="O2"><h2><span class="sn">O2</span> Regional failures at the main-text tolerances</h2>
<p>Table O2.1 gives each region's mean loss at the main-text tolerance under standard CRC, GeoCRC and the regional plug-in. It underlies Figures 7 to 9 of the main text. The intervals resample the scored years, or the events in the earthquake case. The p values are those of the one-sided t test against α, adjusted across the regions of a case (Section <a href="#O3">O3</a>). Standard CRC fails in three flood regions, two wildfire areas and the CEUS. GeoCRC and the plug-in fail nowhere, but the plug-in's losses lie closer to α. On the 19 CEUS events that GeoCRC decides, the area issued intensity VI or more holds a mean of about 293,000 people per event (median about 60,000). Figures O2.1 to O2.3 show the same numbers and, with the tolerance selector, the regional losses at every other tolerance of Section <a href="#O4">O4</a>.</p>
{o2}
{t["o2"]}
</section>

<section id="O3"><h2><span class="sn">O3</span> Power of the regional test and chance exceedances</h2>
<p>A region is called significantly above α when the one-sided t test of its unit losses against α rejects after Holm adjustment across the regions of a case. With few units per region this test detects only clear excesses. Table O3.1 gives, for each region, the excess that it detects with 80% power. When a single region exceeds α, the Holm procedure compares its p value with 0.05/K, so this is the relevant level; the unadjusted excess is shown for reference. The standard deviation is the larger of those under GeoCRC and under standard CRC. GeoCRC's conservative settings compress the spread of its losses, and a region that truly exceeded α would vary more. A resampling check confirms the analytic values: at the adjusted excess, the simulated power is 0.80 to 1.00 (median 0.89).</p>
{o3}
{t["o3"]}
<h3>Regions above α by chance</h3>
<p>A point estimate above α is expected even when every region keeps its promise. To size this, we shifted each region's GeoCRC unit losses so that their mean is exactly α. We then resampled the years with replacement, jointly for all regions, and counted the regions whose mean exceeds α (10,000 draws). In the flood case (17 regions, 10 to 12 region-years with floods each) chance alone places a median of 8 regions above 0.3 (90% interval 5 to 11). GeoCRC places 2 there. In the wildfire case (9 areas, 10 years each) chance places a median of 4 above 0.25 (2 to 7); GeoCRC places none. GeoCRC's few point exceedances are therefore well within chance, as expected from a rule that is conservative by construction.</p>
{chance}
{t["o3b"]}
</section>

<section id="O4"><h2><span class="sn">O4</span> Tolerance sweep and cost at equal protection</h2>
<p>The main text fixes one tolerance per case. Figures O4.1 to O4.3 and Table O4.1 repeat the comparison for tolerances from 0.05 to 0.5. Standard CRC has Holm-significant regional failures from α = 0.15 in the flood case, from 0.2 in the wildfire case and at every tolerance in the earthquake case. GeoCRC has none at any tolerance. At α = 0.05 the floor of 19 earlier units defers most flood and wildfire region-years. At α = 0.1, 31% of flood region-years are certified only by alerting every day. Another 2% are deferred, because a few regions have fewer than nine earlier years with floods.</p>
{fig_tol}
{t["o4"]}
<p>At the same α, standard CRC can cost less only because it lets some regions fail. Table O4.2 and Figure O4.4 therefore compare the rules at equal protection of the worst region. Each rule's tolerance is swept in steps of 0.005. At each level, its cost is that of the cheapest swept setting whose worst region has a mean loss at or below the level, and nothing is interpolated. At the tolerance of each case, standard CRC needs 71 alert days per flood basin-year against 18 for GeoCRC. It flags 51% of small fires against 42%, and adds an earthquake margin of 2.07 MMI units against 1.18. Standard CRC reaches this only at much stricter tolerances of its own: 0.13 for floods, 0.19 for wildfire and 0.035 for earthquakes. With region-years instead of years as units, it needs 68 flood alert days. The regional plug-in reaches the same protection at about the cost of GeoCRC. For earthquakes, a regional bias correction followed by standard CRC needs a smaller margin than either (0.87). The worst region's loss grows with the tolerance for wildfire and earthquakes. For floods, standard CRC and GeoCRC dip by at most 0.007 at strict tolerances, where some years are deferred. The comparison uses realised losses, so it is made in hindsight and describes the scored years. For wildfire the cost is the share of all small fires flagged, as in Figure 8 of the main text. At a level of 0.10, standard CRC keeps the flood regions only by deferring a quarter of the years (206 days).</p>
{fig_front}
{t["o4b"]}
</section>

<section id="O5"><h2><span class="sn">O5</span> Agency-style rules and model recalibration</h2>
<p>The main-text results could depend on the reference rules, which are not what agencies use. We therefore repeated each case with a predictor or rule closer to practice, with the same units, windows and tolerances. Every refit is made only on earlier units, and calibration is strictly time-forward.</p>
<p><b>Wildfire.</b> We used a fire-danger rule in the style of the US National Fire Danger Rating System {{citep:bradshaw1984nfdrs,schlobohm2002nfdrs}}. It flags a fire when the day-before Energy Release Component reaches a high percentile of its area's climatology. At the 90th percentile it leaves 74% of large fires unflagged. With the same index as the score, standard CRC leaves the Southern Area at 0.36, whereas GeoCRC keeps every area at or below 0.25. At the same per-area risk, the learned model flags 21,000 fewer small fires a year than the index alone (Table O5.1). Recalibrating the classifier in each area before deciding does not close the gap. An isotonic recalibration per GACC, fitted each year on the area's earlier fires, matches the probabilities to each area's past rates of large fires. One national cut-off on these probabilities still leaves three areas significantly above 0.25, the worst at 0.54. A calibrated probability says how likely a fire is to grow, not how many large fires a cut-off misses, so it does not equalise the misses between areas.</p>
<p><b>Flood.</b> Alerting at the model's own 2-year or 5-year flow, or at a fixed flood level per gauge, leaves 67% to 95% of floods unwarned. Standard CRC on any of these levels still leaves three regions significantly above 0.3, against none under GeoCRC (Table O5.2). We could not repeat the flood case with archived output of an operational model {{citep:nearing2024global}}. Only 253 of the 1,207 basins have a matching model gauge, too few in the regions that standard CRC leaves exposed.</p>
<p><b>Earthquake.</b> An intensity equation whose distance terms are refitted per region on earlier events closes the gap. Standard CRC then holds both regions (CEUS 0.044, West 0.038). GeoCRC still defers the four earliest CEUS events, because deferral depends on the number of earlier events and not on the model (Table O5.3). When the regional difference is already built into the model, GeoCRC mainly certifies when the regional history suffices. Since one cannot know in advance which case holds, it remains a prudent default.</p>
{o5}
{t["o5a"]}
{t["o5b"]}
{t["o5c"]}
</section>

<section id="O6"><h2><span class="sn">O6</span> Robustness to data and modelling choices</h2>
{t["o6"]}
<p><b>Flood.</b> (i) Static basin indices recomputed on the training years change the forecasts by a median 1.9% only. At α = 0.3 standard CRC still has three Holm-significant regions, and GeoCRC none (pooled 0.229, 18.5 alert days). (ii) Basin-years without observed flow (10% of scored basin-years) carry no floods but count in alert days. Dropping them leaves the losses and tests unchanged and raises alert days by 10–15% for both rules. (iii) The 2-year forecast level computed from out-of-sample forecasts of 1998–2006 is lower by a median factor 0.95; only the uncalibrated reference uses it directly. (iv) Merging flood runs less than seven days apart leaves the conclusions unchanged (GeoCRC: two regions above 0.3 by point estimate, none Holm-significant, 19.5 alert days). (v) With the 5-year flow as the flood level, floods are rarer and the units noisier. Standard CRC has six regions above 0.3 by point estimate, three of them Holm-significant (Rio Grande 0.70). GeoCRC has four above by point estimate and none significant (worst, Rio Grande 0.53), at 11.3 alert days per basin-year. (vi) Pooling region-years instead of years into standard CRC gives it more units but does not protect more regions. The pooled loss is 0.295 against 0.257. Seven regions are above 0.3 by point estimate and four significantly, against five and three, the worst at 0.698 against 0.685, at 10.8 against 13.5 alert days.</p>
<p><b>Wildfire.</b> The main model leaves out the reporting agency and the land owner, which describe how a fire entered the database rather than what is known at discovery. With them (AUC 0.778, α = 0.25), standard CRC had a pooled loss of 0.229 and failed significantly in the Eastern Area (0.327). GeoCRC had 0.220, with no area significantly above the tolerance. The regional plug-in failed in the Eastern Area at every tolerance. Without these features the plug-in failure disappears, while the failures of standard CRC remain (Northern California 0.357, Eastern Area 0.293).</p>
<p><b>Earthquake.</b> A regional mean correction of the IPE, estimated time-forward from earlier events of the region, followed by standard CRC, gives 0.093 in the CEUS and 0.055 in the West. On the 19 CEUS events that GeoCRC certifies, it gives 0.057. Most of its CEUS loss comes from the four earliest CEUS events, which GeoCRC defers. Calibration in the main analysis starts in 2000, although events before 2007 may overlap the equation's fitting data. Such overlap can only make the western residuals, and hence the western margin, too small. Calibrating both regions only on events from 2007 on defers the first nine events of each region. GeoCRC then gives 0.055 in the West (main analysis 0.057; margin 1.06 against 1.04 MMI; VI miss 0.08 against 0.11) and 0.008 in the CEUS. Standard CRC still fails in the CEUS (0.233, Holm-significant) and holds the West (0.009). The central-eastern coefficients of the equation could not be checked against the original publication and are not used.</p>
</section>

<section id="O7"><h2><span class="sn">O7</span> Learned regions, scale and variation within regions</h2>
<p>GeoCRC promises a tolerance in each region, so the promise is only as good as the regions. This section asks three questions. What if no citable partition exists? How does the scale of the regions change the promise? How do misses vary within a region?</p>
<h3>Learned regions</h3>
<p>Where no citable partition exists, regions can be learned from data that never serve as calibration units, for example a structure period before calibration begins. They are found by a spatial-regime regression of the model's error on its drivers {{citep:anselin1990spatial}}, with the number of regions chosen by unit-blocked cross-validation. In our cases this did not improve on the expert partitions. In the flood case, three regions learned from four structure years (1994–1997) left 38% of basins off the learned map, where the single setting applies. At α = 0.3 they left six regions above the tolerance by point estimate and three significantly, as many as standard CRC (five and three). In the wildfire case, two regions were learned from out-of-fold errors of the training years. At α = 0.1, the only tolerance of this ablation, no area was significantly above the tolerance, but the Eastern Area reached 0.15, against 0.06 under GeoCRC. In the earthquake case, six regions were learned from the 72 events before 2016 and could calibrate only on later events. In 2016–2024 they deferred 23 of 25 CEUS units and 31 of 76 western units, whereas the West–CEUS split deferred none. We therefore recommend citable partitions whenever they exist.</p>
<h3>Scale and zoning</h3>
<p>We repeated the flood case with GeoCRC calibrated on HydroBASINS regions of level 2 (8 regions), 3 (17, the main analysis) and 4 (48). We audited each calibration at all three levels (Table O7.1). Each basin is assigned to the polygon that contains its gauge. Level-4 polygons with fewer than ten study basins are merged within their level-3 region, a rule fixed before any loss was computed.</p>
<p>Standard CRC hides failures at coarse scales. Audited on 8 regions, it fails significantly in 2; on 17 regions, in 3; on 48 regions, in 5, with 19 of the 48 above the tolerance by point estimate. GeoCRC has no significant failure at any calibration or audit level. Its promise is, however, only as fine as its regions. Calibrated on 8 regions, it leaves 12 of the 48 finer regions above the tolerance by point estimate, the worst at 0.61. Calibrated on the 48 regions, it leaves 7, the worst at 0.39. The finer calibration costs about the same (16.7 against 16.8 alert days per basin-year). It defers nothing at α = 0.3, because even the small regions have at least three earlier years with floods.</p>
{zoning}
{t["o7"]}
<h3>Misses within regions</h3>
<p>The promise of GeoCRC is regional, so parts of a region can fare worse than the region as a whole (Figure O7.2). Of the 1,190 basins with floods in 2007–2018, 29% missed more than 30% of their floods; among the 472 basins with at least ten floods, 26% did. The share of basins above the tolerance ranges from 20% in the Columbia to 53% in the Lower Mississippi (Table O7.2). A basin saw a median of eight floods, so many of these exceedances are noise. If every basin missed floods independently at its region's pooled rate under GeoCRC, 23% of all basins and 17% of those with at least ten floods would exceed the tolerance by chance. With the region's mean yearly loss as the rate, these shares are 29% and 23%. Floods of one basin are not independent, so the true chance level is somewhat higher. Some variation within regions remains, and the figure is descriptive rather than a test.</p>
{basins}
{t["o7b"]}
</section>

<section id="O8"><h2><span class="sn">O8</span> Short history: higher cost, same risk</h2>
<p>GeoCRC works from a few past events, but a short history makes it cautious (Figure O8.1). With n past units, the past losses must average at most α<sub>n</sub> = α − (B − α)/n. In the flood case, calibrating each region on only its last three years with floods (α<sub>n</sub> = 0.07) keeps every region within the tolerance, with a pooled loss of 0.07. It needs 87 alert days per basin-year, and 11% of region-years can be certified only by alerting every day. With five years the cost falls to 36 days, with nine to 20, and with the full history to 17 (Table O8.1). In the earthquake case, the CEUS margin falls from 3.7 to 2.2 MMI units as its history grows from 9 to 27 events, while the effective target rises from 0 to 0.07.</p>
{short}
{t["o8"]}
</section>

<section id="O9"><h2><span class="sn">O9</span> No trend in losses over time</h2>
<p>The guarantee assumes that the units of a region are exchangeable over time. Table O9.1 shows no trend in the losses of GeoCRC in any case over the scored years. The one clear trend is that of standard CRC in the earthquake case. Its loss falls over time because its largest losses come from the four earliest CEUS events, which GeoCRC defers.</p>
{trend}
{t["o9"]}
</section>
"""


# ------------------------------------------------------------------------------------------------- page, CSS and JS
PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>%%TITLE%%</title>
<meta name="description" content="%%DESC%%">
<style>%%CSS%%</style>
%%SCRIPTS%%
</head>
<body class="%%CLASS%%">
<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<pattern id="hatch" patternUnits="userSpaceOnUse" width="6" height="6" patternTransform="rotate(45)"><rect width="6" height="6" fill="#ffffff" fill-opacity="0"/><line x1="0" y1="0" x2="0" y2="6" stroke="#6B6B6B" stroke-width="1.2" stroke-opacity="0.55"/></pattern>
</defs></svg>
%%TOP%%
<main>
%%BODY%%
<footer><p>Built on %%DATE%% from the outputs of the analysis code that accompanies the manuscript. Figures use Vega-Lite.</p></footer>
</main>
<script id="payload" type="application/json">%%PAYLOAD%%</script>
<script>%%JS%%</script>
</body>
</html>
"""

CSS = """
:root{--ink:#1f1f1f;--ink2:#4a4a4a;--muted:#6b6b6b;--line:#e3e3e3;--bg:#ffffff;--soft:#f6f7f8;--accent:#1f4e99;--alpha:#b03a3a}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 Aptos,"Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 64px}
p,h1,h2,h3,.howto,nav,section>ol{max-width:800px}
h1{font-size:1.75rem;line-height:1.25;margin:.2rem 0 .8rem;font-weight:600}
h2{font-size:1.35rem;line-height:1.3;margin:3rem 0 .8rem;padding-top:.6rem;border-top:1px solid var(--line);font-weight:600}
h2 .sn{color:var(--accent);margin-right:.4rem}
h3{font-size:1.08rem;margin:1.8rem 0 .4rem;font-weight:600}
.kicker{text-transform:uppercase;letter-spacing:.08em;font-size:.8rem;color:var(--muted);margin:0}
.lede{font-size:1.06rem;color:var(--ink2)}
.howto{background:var(--soft);border-radius:8px;padding:.6rem 1rem;font-size:.95rem}
.howto p{margin:.4rem 0}
.toc{columns:2;column-gap:2rem;padding-left:1.2rem;font-size:.95rem}
a{color:var(--accent)}
sub,sup{font-size:.72em;line-height:0}
figure{margin:1.4rem 0 1.8rem}
.fig .panels{display:grid;gap:18px 22px;align-items:start}
.row4{grid-template-columns:repeat(4,minmax(0,1fr))}
.row3{grid-template-columns:repeat(3,minmax(0,1fr))}
.row1{grid-template-columns:minmax(0,1fr)}
.row2{grid-template-columns:repeat(2,minmax(0,1fr))}
.map3{grid-template-columns:minmax(0,1fr) minmax(0,1fr)}
.panel{min-width:0}
.ph{font-size:15px;margin:0 0 4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.ph b{margin-right:.35rem}
.chart{width:100%;min-height:60px}
.chart .vega-embed{width:100%;display:block}
.chart .vega-embed summary{display:none}
figcaption{font-size:.93rem;color:var(--ink2);max-width:900px;margin-top:.7rem}
figcaption .lab{font-weight:600;color:var(--ink)}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;justify-content:center;margin:10px 0 0;font-size:13px}
.lg{display:inline-flex;align-items:center;gap:6px;border:0;background:none;padding:3px 6px;border-radius:6px;font:inherit;color:var(--ink);cursor:pointer}
.lg.static{cursor:default}
button.lg:hover{background:var(--soft)}
button.lg[aria-pressed=false]{opacity:.35}
button.lg[aria-pressed=false] span{text-decoration:line-through}
.key{columns:2;column-gap:1.4rem;list-style:none;padding:0;margin:8px 0 0;font-size:13px}
.key b{display:inline-block;min-width:1.6em;text-align:right;margin-right:.4em}
.tabs{display:flex;flex-wrap:wrap;gap:6px;margin:1rem 0 .2rem}
.tabs button,.seg button{font:inherit;font-size:14px;border:1px solid #cfd4da;background:#fff;color:var(--ink);border-radius:999px;padding:4px 12px;cursor:pointer}
.tabs button[aria-selected=true],.seg button[aria-pressed=true]{background:var(--accent);border-color:var(--accent);color:#fff}
.seg{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:.2rem 0 .6rem}
.seglab{font-size:14px;color:var(--muted);margin-right:4px}
.tbl{margin:1.2rem 0 2rem}
.tbl figcaption{margin:0 0 .5rem}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch;border-top:1.5px solid var(--ink);border-bottom:1.5px solid var(--ink)}
table{border-collapse:collapse;font-size:13.5px;min-width:100%;font-variant-numeric:tabular-nums}
th,td{padding:5px 9px;white-space:nowrap;text-align:left}
td.r,th.r{text-align:right}
thead tr.grp th{font-weight:500;text-align:center;border-bottom:1px solid #9a9a9a;padding-bottom:2px}
thead tr.grp th.e{border-bottom:0}
thead tr.hd th{font-weight:600;border-bottom:1px solid var(--ink);cursor:pointer;user-select:none}
thead tr.hd th[aria-sort=ascending]::after{content:" ▲";font-size:.7em}
thead tr.hd th[aria-sort=descending]::after{content:" ▼";font-size:.7em}
tbody tr:nth-child(even){background:#fafbfc}
tbody tr:hover{background:#eef3fa}
tfoot td{border-top:1px solid #9a9a9a;font-weight:600}
td b{font-weight:700}
.dl{margin-top:.5rem;font:inherit;font-size:13px;border:1px solid #cfd4da;background:#fff;border-radius:6px;padding:3px 10px;cursor:pointer}
.dl:hover{background:var(--soft)}
.refs{font-size:.92rem;padding-left:1.4rem}
.refs li{margin:.3rem 0}
footer{margin-top:3rem;color:var(--muted);font-size:.85rem;border-top:1px solid var(--line);padding-top:.8rem}
.stagebar{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 0 .3rem}
.sbtn{font:inherit;font-size:14px;border:1px solid #cfd4da;background:#fff;color:var(--ink);border-radius:999px;padding:4px 14px;cursor:pointer}
.sbtn.play{background:var(--accent);border-color:var(--accent);color:#fff;min-width:5.4em}
.scrub{flex:1 1 220px;min-width:140px;accent-color:var(--accent)}
.steplab{font-weight:600;color:var(--accent);min-width:4.2em}
.stagecap{min-height:3.3em;margin:.2rem 0 .5rem;font-size:.98rem}
.stagewrap{border:1px solid var(--line);border-radius:8px;padding:4px;background:#fff}
.stage{width:100%;height:auto;display:block;font-family:inherit}
.stage .spanel{cursor:default}
.cbar{display:inline-block;width:110px;height:10px;border-radius:2px;border:1px solid #bdbdbd;background:linear-gradient(90deg,#2B6CB0 0%,#EDEDED 30%,#B2182B 100%)}
.stagekey{justify-content:flex-start}
table.verdict{min-width:640px}
table.verdict th,table.verdict td{white-space:normal;vertical-align:top;padding:7px 10px}
table.verdict thead th{cursor:default}
table.verdict tbody th{font-weight:400;width:38%}
table.verdict tr.vcase th{font-weight:600;background:#f6f7f8;padding:5px 10px;color:var(--ink)}
table.verdict tbody tr:nth-child(even){background:none}
.vn{display:block;font-weight:600}
.vd{display:block;font-size:12.5px;color:var(--ink2);margin-top:2px;line-height:1.35}
.vb{display:inline-block;font-weight:600;font-size:12.5px;border-radius:999px;padding:1px 9px}
.vb.fail{background:#F6D5D2;color:#B3261E}.vb.hold{background:#DCE6F2;color:#1F4E99}.vb.na{background:#EFEFEF;color:#6b6b6b}
#vg-tooltip-element td.key{max-width:none}
#vg-tooltip-element{font-family:Aptos,"Segoe UI",system-ui,sans-serif;font-size:12px}
.hero{text-align:center;padding:2.4rem 0 .6rem}
.hero p,.hero h1{margin-left:auto;margin-right:auto}
.ptitle{font-size:clamp(1.7rem,3.3vw,2.55rem);line-height:1.2;font-weight:650;letter-spacing:-.01em;max-width:940px;margin:.7rem auto .8rem}
.authors{font-size:1.1rem;color:var(--ink2);margin-bottom:1.1rem}
.links{display:flex;flex-wrap:wrap;justify-content:center;gap:10px}
.pill{display:inline-flex;align-items:center;gap:7px;background:#363636;color:#fff;text-decoration:none;border-radius:999px;padding:7px 17px;font-size:15px}
.pill:hover{background:#111}
.home .teaser{margin-top:2rem}
.teaser .stagefig{margin:0}
.home .stagefig figcaption{text-align:center;margin:.9rem auto 0}
.probbar{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:8px;margin:.8rem 0 0}
.scn{font:inherit;font-size:14px;border:1.5px solid #cfd4da;background:#fff;color:var(--ink2);border-radius:999px;padding:5px 14px;cursor:pointer;transition:background .2s,border-color .2s,color .2s}
.scn b{color:var(--accent);margin-right:2px}
.scn[aria-current]{background:var(--accent);border-color:var(--accent);color:#fff}
.scn[aria-current] b{color:#fff}
.probfig figcaption.src{font-size:.82rem;color:var(--muted);text-align:center;margin:.6rem auto 0}
.home h2{border-top:0;text-align:center;margin:0 auto 1rem;padding-top:0;font-size:1.6rem;max-width:none}
.home section{margin-top:3.2rem}
.band{background:var(--soft);border-radius:14px;padding:1.6rem 1.6rem 1.8rem}
.band p{margin:0 auto;font-size:1.06rem}
.cards3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:18px}
.rulebar{display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:10px;margin:0 0 1.2rem}
.rbtn{display:inline-flex;align-items:center;gap:4px;font:inherit;text-align:left;border:1.5px solid #cfd4da;background:#fff;color:var(--ink);border-radius:12px;padding:6px 14px 6px 8px;cursor:pointer;transition:border-color .2s,background .2s}
.rbtn b{display:block;font-size:15px}
.rbtn small{display:block;font-size:12.5px;color:var(--muted)}
.rbtn[aria-pressed=true]{border-color:var(--accent);background:#EEF3FA}
.rbtn[data-v=std][aria-pressed=true]{border-color:#7F7F7F;background:#F3F3F3}
.mapcard{border:1px solid var(--line);border-radius:14px;padding:14px 16px 14px;background:#fff;min-width:0}
.mapcard h3{margin:0;font-size:1.15rem}
.mapcard .meta{margin:.1rem 0 .4rem;color:var(--muted);font-size:.9rem}
.count{margin:.2rem 0 .3rem;font-size:.98rem}
.rv{font-variant-numeric:tabular-nums;color:var(--accent);transition:color .3s}
.count .rv{font-size:1.9rem;line-height:1;margin-right:.15rem;vertical-align:-0.12em}
.rv.bad{color:#B3261E}
.cost .rv{color:var(--ink)}
.cost{margin:.5rem 0 0;font-size:.92rem;color:var(--ink2)}
.resmap path{transition:fill .7s ease}
.ckey{display:grid;grid-template-columns:minmax(0,1fr);gap:2px;margin:.3rem auto 0;max-width:260px;font-size:12px;color:var(--ink2)}
.ckl{text-align:center}
.cgr{height:9px;border-radius:2px;border:1px solid #d0d0d0;background:linear-gradient(90deg,#2B6CB0 0%,#EDEDED 50%,#B2182B 100%)}
.ckt{display:flex;justify-content:space-between;font-variant-numeric:tabular-nums}
.note{font-size:.9rem;color:var(--muted);text-align:center;max-width:860px;margin:1.1rem auto 0}
.sub{text-align:center;margin:0 auto 1.3rem;color:var(--ink2)}
.sgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:14px}
.scard{display:grid;grid-template-columns:auto minmax(0,1fr);align-content:start;column-gap:12px;row-gap:4px;border:1px solid var(--line);border-radius:12px;padding:14px 16px;text-decoration:none;color:var(--ink);background:#fff;transition:border-color .15s,box-shadow .15s,transform .15s}
.scard:hover{border-color:#9FB5D6;box-shadow:0 4px 14px rgba(31,78,153,.10);transform:translateY(-1px)}
.sbadge{grid-row:1/3;align-self:start;background:var(--accent);color:#fff;font-weight:600;border-radius:8px;min-width:2.5em;text-align:center;padding:3px 6px;font-size:.9rem}
.stitle{font-weight:600;line-height:1.3}
.sres{font-size:.88rem;color:var(--ink2);line-height:1.45}
.topwrap{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.96);border-bottom:1px solid var(--line);-webkit-backdrop-filter:blur(6px);backdrop-filter:blur(6px)}
.bar{display:flex;align-items:baseline;gap:10px;max-width:1180px;margin:0 auto;padding:10px 16px 2px}
.brand{font-weight:700;font-size:1.1rem;color:var(--ink);text-decoration:none}
.bsub{color:var(--muted);font-size:.92rem}
.bhome{margin-left:auto;font-size:.92rem;text-decoration:none}
.secnav{display:flex;gap:4px;overflow-x:auto;max-width:1180px;margin:0 auto;padding:4px 12px 8px;scrollbar-width:none}
.secnav::-webkit-scrollbar{display:none}
.secnav a{white-space:nowrap;text-decoration:none;color:var(--ink2);font-size:13.5px;padding:3px 10px;border-radius:999px}
.secnav a:hover{background:var(--soft)}
.secnav a[aria-current]{background:var(--accent);color:#fff}
.supp section[id]{scroll-margin-top:96px}
.stitle1{font-size:1.75rem;margin:1.6rem 0 .6rem}
details.howto summary{cursor:pointer;font-weight:600;font-size:.95rem;padding:.15rem 0}
@media (max-width:980px){.row4{grid-template-columns:repeat(2,minmax(0,1fr))}.row3{grid-template-columns:repeat(2,minmax(0,1fr))}.cards3{grid-template-columns:minmax(0,1fr);max-width:560px;margin:0 auto}}
@media (max-width:760px){.map3,.row2{grid-template-columns:minmax(0,1fr)}.topwrap{position:static}.supp section[id]{scroll-margin-top:12px}.hero{padding-top:1.4rem}}
@media (max-width:560px){.row4,.row3{grid-template-columns:minmax(0,1fr)}.toc{columns:1}h1{font-size:1.45rem}.key{columns:2}.band{padding:1.2rem 1rem 1.4rem}.bsub{display:none}.rbtn small{display:none}.rbtn{padding:6px 12px 6px 6px}}
"""

JS = r"""
(function () {
  "use strict";
  var P = JSON.parse(document.getElementById("payload").textContent);
  var VIEWS = {}, GROUPS = {}, STATE = {};
  function st(g) { return STATE[g] || (STATE[g] = { off: [], hl: "", alpha: null, rule: null }); }
  function specFor(id) {
    var s = JSON.parse(JSON.stringify(P.specs[id]));
    var ds = s._ds || []; delete s._ds;
    s.$schema = "https://vega.github.io/schema/vega-lite/v5.json";
    s.datasets = {}; ds.forEach(function (n) { s.datasets[n] = P.data[n]; });
    s.config = P.config; s.autosize = { type: "fit-x", contains: "padding" };
    return s;
  }
  function setSig(v, name, val) { try { v.signal(name, val); } catch (e) { return false; } return true; }
  function sync(g) {
    var s = st(g);
    (GROUPS[g] || []).forEach(function (id) {
      var v = VIEWS[id]; if (!v) return;
      setSig(v, "off", s.off.slice()); setSig(v, "hl", s.hl);
      if (s.alpha !== null) setSig(v, "alpha", s.alpha);
      if (s.rule !== null) setSig(v, "rule", s.rule);
      v.runAsync();
    });
  }
  function setHL(g, series) { var s = st(g); if (s.hl === series) return; s.hl = series; sync(g); }
  function render(el) {
    if (el.dataset.state) return Promise.resolve();
    el.dataset.state = "loading";
    var id = el.id, g = el.dataset.group;
    return vegaEmbed(el, specFor(id), { actions: false, renderer: "svg", logLevel: vega.Error }).then(function (r) {
      VIEWS[id] = r.view; el.dataset.state = "done";
      if (g) {
        (GROUPS[g] = GROUPS[g] || []).push(id); sync(g);
        r.view.addEventListener("pointerover", function (e, item) {
          var d = item && item.datum; if (d && typeof d.series === "string") setHL(g, d.series);
        });
        r.view.addEventListener("pointerout", function () { setHL(g, ""); });
      }
    }).catch(function (err) { el.dataset.state = "error"; el.textContent = "This figure could not be drawn (" + err.message + ")."; console.error(id, err); });
  }
  // draw the figures one after another (hidden tab panels wait until shown), so the page stays responsive
  var queue = Promise.resolve();
  function watch(root) {
    root.querySelectorAll(".chart").forEach(function (el) {
      if (el.closest("[hidden]")) return;
      queue = queue.then(function () { return render(el); }).then(function () { return new Promise(function (ok) { setTimeout(ok, 0); }); });
    });
  }
  // legends: click toggles a series in every panel of the figure, hover highlights it
  document.querySelectorAll("button.lg").forEach(function (b) {
    var g = b.dataset.group, s = b.dataset.series;
    b.addEventListener("click", function () {
      var o = st(g).off, i = o.indexOf(s);
      if (i < 0) o.push(s); else o.splice(i, 1);
      b.setAttribute("aria-pressed", i < 0 ? "false" : "true"); sync(g);
    });
    b.addEventListener("mouseenter", function () { setHL(g, s); });
    b.addEventListener("mouseleave", function () { setHL(g, ""); });
    b.addEventListener("focus", function () { setHL(g, s); });
    b.addEventListener("blur", function () { setHL(g, ""); });
  });
  // tolerance selectors
  document.querySelectorAll(".seg[data-alpha]").forEach(function (seg) {
    var g = seg.dataset.alpha;
    seg.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      seg.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
      st(g).alpha = +b.dataset.v; sync(g);
    });
  });
  // rule switch of the home-page maps: every map of the group shows one rule, with its counts and costs; it alternates on its
  // own once the maps are in view, until the reader picks a rule
  document.querySelectorAll("[data-rulebar]").forEach(function (bar) {
    var g = bar.dataset.rulebar, auto = bar.querySelector(".auto"), timer = null;
    function set(r) {
      bar.querySelectorAll("button[data-v]").forEach(function (x) { x.setAttribute("aria-pressed", x.dataset.v === r ? "true" : "false"); });
      document.querySelectorAll('.rv[data-g="' + g + '"]').forEach(function (e) { e.textContent = e.dataset[r]; e.classList.toggle("bad", e.dataset[r + "Bad"] === "1"); });
      st(g).rule = r; sync(g);
    }
    function flip() { set(st(g).rule === "geo" ? "std" : "geo"); }
    function stop() { clearInterval(timer); timer = null; auto.textContent = "Play"; }
    function start() { clearInterval(timer); timer = setInterval(flip, 3000); auto.textContent = "Pause"; }
    bar.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      if (b === auto) { if (timer) stop(); else { flip(); start(); } }
      else { stop(); set(b.dataset.v); }
    });
    st(g).rule = "std";
    if ("IntersectionObserver" in window && !window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      new IntersectionObserver(function (es, obs) { if (es[0].isIntersecting) { obs.disconnect(); if (auto.textContent === "Pause") start(); } },
                               { threshold: 0.35 }).observe(bar.parentNode);
    } else stop();
  });
  // case tabs
  document.querySelectorAll(".tabs").forEach(function (bar) {
    bar.addEventListener("click", function (e) {
      var b = e.target.closest("button"); if (!b) return;
      var grp = b.dataset.tabs, key = b.dataset.tab;
      bar.querySelectorAll("button").forEach(function (x) { x.setAttribute("aria-selected", x === b ? "true" : "false"); });
      document.querySelectorAll('.tabpanel[data-tabs="' + grp + '"]').forEach(function (p) {
        if (p.dataset.tab === key) { p.hidden = false; watch(p); p.querySelectorAll(".chart").forEach(function (el) { if (VIEWS[el.id]) VIEWS[el.id].resize().runAsync(); }); }
        else p.hidden = true;
      });
    });
  });
  // tables: sortable, CSV download
  function strip(h) { var d = document.createElement("div"); d.innerHTML = h; return d.textContent; }
  function drawTable(id) {
    var t = P.tables[id], el = document.getElementById(id); if (!t || !el) return;
    var h = "<thead>";
    if (t.groups) {
      h += '<tr class="grp">' + t.groups.map(function (g) { return '<th colspan="' + g[1] + '"' + (g[0] ? "" : ' class="e"') + ">" + g[0] + "</th>"; }).join("") + "</tr>";
    }
    h += '<tr class="hd">' + t.cols.map(function (c, i) { return '<th scope="col" class="' + c[1] + '" data-i="' + i + '" tabindex="0">' + c[0] + "</th>"; }).join("") + "</tr></thead><tbody></tbody>";
    if (t.foot) h += "<tfoot>" + t.foot.map(function (r) { return "<tr>" + r.map(function (c, i) { return '<td class="' + t.cols[i][1] + '">' + c + "</td>"; }).join("") + "</tr>"; }).join("") + "</tfoot>";
    el.innerHTML = h;
    var body = el.querySelector("tbody"), rows = t.rows.slice();
    function fill() {
      body.innerHTML = rows.map(function (r) {
        return "<tr>" + r.map(function (c, i) { var d = String(c.d).replace(/&/g, "&amp;").replace(/</g, "&lt;"); return '<td class="' + t.cols[i][1] + '">' + (c.b ? "<b>" + d + "</b>" : d) + "</td>"; }).join("") + "</tr>";
      }).join("");
    }
    fill();
    el.querySelectorAll("tr.hd th").forEach(function (th) {
      function sort() {
        var i = +th.dataset.i, asc = th.getAttribute("aria-sort") !== "ascending";
        el.querySelectorAll("tr.hd th").forEach(function (x) { x.removeAttribute("aria-sort"); });
        th.setAttribute("aria-sort", asc ? "ascending" : "descending");
        rows.sort(function (a, b) {
          var x = a[i].v, y = b[i].v;
          if (typeof x === "number" && typeof y === "number") return asc ? x - y : y - x;
          return asc ? String(x).localeCompare(String(y)) : String(y).localeCompare(String(x));
        });
        fill();
      }
      th.addEventListener("click", sort);
      th.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); sort(); } });
    });
  }
  function csv(id) {
    var t = P.tables[id], q = function (s) { s = String(s); return /[",\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s; };
    var head = t.cols.map(function (c, i) {
      var g = "", k = 0; (t.groups || []).forEach(function (x) { if (i >= k && i < k + x[1] && x[0]) g = x[0] + ": "; k += x[1]; });
      return q(g + c[0]);
    });
    var lines = [head.join(",")].concat(t.rows.map(function (r) { return r.map(function (c) { return q(c.d); }).join(","); }));
    (t.foot || []).forEach(function (r) { lines.push(r.map(q).join(",")); });
    var blob = new Blob(["﻿" + lines.join("\n")], { type: "text/csv;charset=utf-8" });
    var a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "geocrc_" + t.name + ".csv";
    document.body.appendChild(a); a.click(); setTimeout(function () { URL.revokeObjectURL(a.href); a.remove(); }, 0);
  }
  Object.keys(P.tables).forEach(drawTable);
  document.querySelectorAll("button.dl").forEach(function (b) { b.addEventListener("click", function () { csv(b.dataset.table); }); });
  watch(document);
})();
"""


NAV_JS = r"""
(function () {
  "use strict";
  // section menu of the supplement page: mark the section being read and keep its entry in view
  var nav = document.querySelector(".secnav"); if (!nav || !("IntersectionObserver" in window)) return;
  var links = {}, seen = {}, ids = [];
  nav.querySelectorAll('a[href^="#"]').forEach(function (a) { var id = a.getAttribute("href").slice(1); links[id] = a; ids.push(id); });
  var obs = new IntersectionObserver(function (es) {
    es.forEach(function (e) { seen[e.target.id] = e.isIntersecting; });
    var cur = ids.filter(function (id) { return seen[id]; })[0]; if (!cur) return;
    ids.forEach(function (id) { if (id === cur) links[id].setAttribute("aria-current", "true"); else links[id].removeAttribute("aria-current"); });
    var a = links[cur]; nav.scrollLeft = a.offsetLeft - (nav.clientWidth - a.offsetWidth) / 2;
  }, { rootMargin: "-110px 0px -55% 0px" });
  ids.forEach(function (id) { var s = document.getElementById(id); if (s) obs.observe(s); });
})();
"""

PROB_JS = r"""
(function () {
  "use strict";
  // The research problem in five scenes, one headline each.
  // 1. A decision from a forecast: alert if the forecast reaches the flood level. 2. The model is imperfect: the flood came
  // without warning, and trusting the forecast as it is misses most floods. 3. Risk control: lower the alert line until past
  // floods missed stay within a tolerance; one line for all regions (standard CRC); here still no alert. 4. The failures of
  // that one line are uneven across space. 5. GeoCRC: an alert line for each region, from its own past floods; the region
  // keeps the tolerance at its own price, and this flood is warned.
  // Flows are shown as multiples of the flood level: observed flow / observed 2-year flow, forecast / the model's own
  // 2-year flow. On this scale the flood level is 1 and an alert line sits at its multiplier lambda.
  var fig = document.getElementById("probfig"); if (!fig) return;
  var P = JSON.parse(document.getElementById("payload").textContent), D = P.data, Q = D.problem, S = D.stage;
  var NS = "http://www.w3.org/2000/svg", A = S.alpha;
  var svg = fig.querySelector("svg.stage"), playBtn = fig.querySelector(".play"), btns = [].slice.call(fig.querySelectorAll(".scn"));
  var F = Q.floods.reduce(function (a, b) { return b.peak > a.peak ? b : a; });
  var T = F.i - 1, P0 = Math.max(0, T - 7), P1 = Math.min(Q.obs.length - 1, T + 3), n = P1 - P0 + 1, jT = T - P0;
  var obs = Q.obs.slice(P0, P1 + 1).map(function (v) { return v / Q.q2; }), fT = Q.fc[T] / Q.q2p;
  var LSTD = F.lam_std, LGEO = F.lam_geo;
  var MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
  var td = new Date(Date.UTC(+Q.start.slice(0, 4), +Q.start.slice(5, 7) - 1, +Q.start.slice(8, 10)) + T * 864e5);
  var tday = td.getUTCDate() + " " + MONTHS[td.getUTCMonth()];
  var info = {}; D.m_reg.forEach(function (g) { info[g.series] = g; });
  var regs = S.regions.map(function (r) {
    var g = info[r.name]; return { name: r.name, d: r.d, lx: r.lx, ly: r.ly, v: g.loss_std, vg: g.loss_geo, fail: g.fail_std, failg: g.fail_geo };
  });
  var home = info[Q.region], hi = regs.filter(function (r) { return r.name === Q.region; })[0];
  var pct = function (v) { return Math.round(v * 100) + "%"; };
  var days = function (v) { return v < 10 ? v.toFixed(1) : String(Math.round(v)); };
  var SC = [0, 8, 15.5, 27, 34], T_END = 47.5;                            // scene starts and end (seconds)
  function ease(x) { x = x < 0 ? 0 : x > 1 ? 1 : x; return x * x * (3 - 2 * x); }
  function lin(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
  function hex(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
  var C0 = hex("#2B6CB0"), C1 = hex("#EDEDED"), C2 = hex("#B2182B"), PALE = hex("#F7F7F7");
  var RED = "#B3261E", BLUE = "#1F4E99", INK = "#1A1A1A", GREY = "#4D4D4D";
  function rgbOf(v) {
    var a, b, f; if (v <= A) { a = C0; b = C1; f = v / A; } else { a = C1; b = C2; f = Math.min(1, (v - A) / (1 - A)); }
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  function mix(a, b, f) { return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]; }
  function css(c) { return "rgb(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + ")"; }
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e;
  }
  function vis(e, o) { e.setAttribute("opacity", o.toFixed(3)); e.style.visibility = o > 0.001 ? "visible" : "hidden"; }
  function text(parent, x, y, lines, attrs, gap) {                       // one or more lines, white outline for legibility
    var g = el("g", {}, parent);
    [true, false].forEach(function (back) {
      lines.forEach(function (s, j) {
        var a = Object.assign({ x: x, y: y + j * (gap || 0) }, attrs);
        if (back) Object.assign(a, { stroke: "#FFFFFF", "stroke-width": 5, "stroke-linejoin": "round" });
        el("text", a, g).textContent = s;
      });
    });
    return g;
  }
  function card(parent, x, y, w, h, stroke, rows) {                      // rows: [dy, size, weight, fill, text]
    var g = el("g", {}, parent);
    el("rect", { x: x, y: y, width: w, height: h, rx: 12, fill: "#FFFFFF", stroke: stroke, "stroke-width": 2 }, g);
    rows.forEach(function (r) { el("text", { x: x + 16, y: y + r[0], "font-size": r[1], "font-weight": r[2], fill: r[3] }, g).textContent = r[4]; });
    return g;
  }
  function pill(parent, x, y, w, h, label, color, fill) {
    var g = el("g", {}, parent);
    el("rect", { x: x, y: y, width: w, height: h, rx: h / 2, fill: fill, stroke: color, "stroke-width": 2 }, g);
    el("text", { x: x + w / 2, y: y + h / 2 + h * 0.18, "font-size": h * 0.5, "font-weight": 800, "text-anchor": "middle", fill: color }, g).textContent = label;
    return g;
  }
  var L, G = {}, t = 0, mode = null;
  function layout(cw) {
    var wide = cw >= 760, o = { wide: wide };
    if (wide) { o.W = 1200; o.H = 640; o.h1 = 46; o.h2 = 22; o.fs = 21; o.x0 = 90; o.x1 = 1110; o.y0 = 200; o.y1 = 560; o.ty = 74; }
    else { o.W = 420; o.H = 760; o.h1 = 29; o.h2 = 16; o.fs = 16; o.x0 = 26; o.x1 = 394; o.y0 = 250; o.y1 = 590; o.ty = 48; }
    var top = wide ? 140 : 150, bottom = wide ? 20 : 220;
    o.ms = Math.min((o.W - (wide ? 40 : 10)) / S.w, (o.H - top - bottom) / S.h);
    o.mx = (o.W - S.w * o.ms) / 2; o.my = top + (o.H - top - bottom - S.h * o.ms) / 2;
    return o;
  }
  var VLO = 0.1, VHI = Math.max.apply(null, obs) * 1.25;
  function X(j) {                                                         // the past and the next three days get half the width each
    var xT = (L.x0 + L.x1) / 2;
    return j <= jT ? L.x0 + j / jT * (xT - L.x0) : xT + (j - jT) / (n - 1 - jT) * (L.x1 - xT);
  }
  function Y(v) {                                                         // log scale: low flows and the alert lines stay apart
    return L.y1 - Math.log(Math.max(v, VLO) / VLO) / Math.log(VHI / VLO) * (L.y1 - L.y0);
  }
  function path(a, b) { var s = ""; for (var j = a; j <= b; j++) s += (j > a ? "L" : "M") + X(j).toFixed(1) + "," + Y(obs[j]).toFixed(1); return s; }
  var HEAD = [["Decisions rest on AI forecasts", "But the model is imperfect", "Risk control: lower the alert line",
               "One line fails some regions", "GeoCRC: an alert line for each region"],
              [["Decisions rest", "on AI forecasts"], ["But the model", "is imperfect"], ["Risk control: lower", "the alert line"],
               ["One line fails", "some regions"], ["GeoCRC: an alert", "line for each region"]]];
  var SUB = [["Black River, New Mexico, evening of " + tday + " " + td.getUTCFullYear() + ": alert or not?",
              "The next day, the flood came without warning",
              "Decision makers set a tolerance: at most " + pct(A) + " of floods missed, on average",
              "One alert line for all " + regs.length + " flood regions, " + Q.years[0] + "–" + Q.years[1],
              "Each region keeps the same " + pct(A) + " tolerance, from its own past floods"],
             [["Black River, New Mexico,", tday + " " + td.getUTCFullYear() + ": alert or not?"],
              ["The next day, the flood", "came without warning"],
              ["Decision makers set a tolerance: at", "most " + pct(A) + " of floods missed, on average"],
              ["One alert line for all " + regs.length + " flood", "regions, " + Q.years[0] + "–" + Q.years[1]],
              ["Same " + pct(A) + " tolerance in every region,", "from the region's own past floods"]]];
  function build() {
    L = layout(svg.getBoundingClientRect().width || fig.clientWidth);
    mode = L.wide; svg.innerHTML = ""; svg.setAttribute("viewBox", "0 0 " + L.W + " " + L.H);
    var fs = L.fs, k = L.wide ? 0 : 1, W = L.wide, defs = el("defs", {}, svg);
    G.cobs = el("rect", { x: 0, y: 0, width: 0, height: L.H }, el("clipPath", { id: "pc-obs" }, defs));   // the past
    G.cfc = el("rect", { x: 0, y: 0, width: 0, height: L.H }, el("clipPath", { id: "pc-fc" }, defs));    // the next three days
    // scenes 4-5: the map, zoomed out around the gauge
    G.map = el("g", {}, svg);
    var mg = el("g", { transform: "translate(" + L.mx.toFixed(1) + "," + L.my.toFixed(1) + ") scale(" + L.ms.toFixed(4) + ")" }, G.map);
    el("path", { d: S.land, fill: "#F2F2F2", stroke: "none" }, mg);
    G.regs = regs.map(function (r) {
      var p = el("path", { d: r.d, fill: "#F7F7F7", stroke: "#FFFFFF", "stroke-width": 1.4, "vector-effect": "non-scaling-stroke" }, mg);
      el("title", {}, p).textContent = r.name + ": " + pct(r.v) + " of floods missed with one line, " + pct(r.vg) + " with GeoCRC"; return p;
    });
    G.outl = regs.map(function (r) {
      return r.fail ? el("path", { d: r.d, fill: "none", stroke: RED, "stroke-width": 3, "vector-effect": "non-scaling-stroke" }, mg) : null;
    });
    var gm = S.gauges[S.mark]; G.P = [L.mx + gm[0] * L.ms, L.my + gm[1] * L.ms];
    el("circle", { cx: G.P[0], cy: G.P[1], r: W ? 7 : 6, fill: INK, stroke: "#FFFFFF", "stroke-width": 2 }, G.map);
    // scenes 4-5: the pooled and the regional numbers, one line (std) then GeoCRC (geo)
    var hx = L.mx + hi.lx * L.ms, hy = L.my + hi.ly * L.ms, bw = W ? 370 : 190, bh = W ? 150 : 128;
    var ax = W ? 40 : 14, ay = W ? 170 : L.H - bh - 22, rx = W ? 40 : L.W - bw - 14, ry = W ? L.H - bh - 40 : ay;
    var big = W ? 60 : 44;
    G.avg = el("g", {}, svg);
    G.avgS = card(G.avg, ax, ay, bw, bh, BLUE, [[W ? 66 : 54, big, 800, BLUE, pct(S.loss_std)], [W ? 98 : 80, fs, 400, INK, W ? "of floods missed, all regions" : "missed, all regions"],
                                                [W ? 128 : 108, fs, 700, BLUE, "✓ within " + pct(A)]]);
    G.avgG = card(G.avg, ax, ay, bw, bh, BLUE, [[W ? 66 : 54, big, 800, BLUE, pct(S.loss_geo)], [W ? 98 : 80, fs, 400, INK, W ? "of floods missed, all regions" : "missed, all regions"],
                                                [W ? 128 : 108, fs, 700, BLUE, W ? "✓ no region significantly above" : "✓ no region clearly above"]]);
    G.rio = el("g", {}, svg);
    el("line", { x1: W ? rx + bw : rx + bw / 2, y1: W ? ry + bh / 2 : ry, x2: hx, y2: hy, stroke: GREY, "stroke-width": 2 }, G.rio);
    el("circle", { cx: hx, cy: hy, r: 5, fill: GREY }, G.rio);
    G.rioS = card(G.rio, rx, ry, bw, bh, RED, [[W ? 66 : 54, big, 800, RED, pct(hi.v)], [W ? 98 : 80, fs, 400, INK, "of floods missed in"],
                                               [W ? 128 : 108, fs, 700, RED, "the " + hi.name + " ✗"]]);
    G.rioG = card(G.rio, rx, ry, bw, bh, BLUE, [[W ? 66 : 54, big, 800, BLUE, pct(hi.vg)], [W ? 98 : 80, fs, 400, INK, W ? "missed in the " + hi.name + " ✓" : hi.name + " ✓"],
                                                [W ? 128 : 108, fs - (W ? 1 : 2), 700, GREY, W ? "price: " + days(home.days_geo) + " alert days a year, not " + days(home.days_std) : days(home.days_geo) + " alert days, not " + days(home.days_std)]]);
    // scenes 1-3 and the end of 5: the decision evening, its known past and its unknown next three days
    G.h = el("g", {}, svg);
    var xT = X(jT), top = L.y0 - (W ? 34 : 30);
    G.shade = el("rect", { x: xT, y: top, width: L.x1 - xT, height: L.y1 - top, fill: "#EDEDED" }, G.h);
    G.unk = text(G.h, (xT + L.x1) / 2, (top + Y(1)) / 2 + (W ? 22 : 16), ["?"], { "font-size": W ? 64 : 48, "font-weight": 800, "text-anchor": "middle", fill: "#B5B5B5" });
    el("line", { x1: L.x0, x2: L.x1, y1: L.y1, y2: L.y1, stroke: "#9A9A9A", "stroke-width": 1.2 }, G.h);
    G.zl = [text(G.h, (L.x0 + xT) / 2, L.y1 + fs + 10, [W ? "Past week: known" : "Past: known"], { "font-size": fs, "font-weight": 700, "text-anchor": "middle", fill: "#2B5F9E" }),
            text(G.h, (xT + L.x1) / 2, L.y1 + fs + 10, ["Next 3 days: unknown"], { "font-size": fs, "font-weight": 700, "text-anchor": "middle", fill: "#6B6B6B" }),
            text(G.h, (xT + L.x1) / 2, L.y1 + fs + 10, [W ? "Next 3 days: what happened" : "What happened"], { "font-size": fs, "font-weight": 700, "text-anchor": "middle", fill: "#2B5F9E" })];
    G.now = el("g", {}, G.h);
    el("line", { x1: xT, x2: xT, y1: top, y2: L.y1, stroke: INK, "stroke-width": 2 }, G.now);
    text(G.now, xT, top - 10, ["Now"], { "font-size": fs + 1, "font-weight": 800, "text-anchor": "middle", fill: INK });
    el("path", { d: path(0, jT), fill: "none", stroke: "#2B5F9E", "stroke-width": W ? 4 : 3, "stroke-linejoin": "round", "clip-path": "url(#pc-obs)" }, G.h);
    el("path", { d: path(jT, n - 1), fill: "none", stroke: "#2B5F9E", "stroke-width": W ? 4 : 3, "stroke-linejoin": "round", "clip-path": "url(#pc-fc)" }, G.h);
    G.flv = el("g", {}, G.h);
    el("line", { x1: L.x0, x2: L.x1, y1: Y(1), y2: Y(1), stroke: "#B2282B", "stroke-width": 2, "stroke-dasharray": "8 6" }, G.flv);
    text(G.flv, L.x0, Y(1) - 10, ["Flood level"], { "font-size": fs, "font-weight": 700, fill: "#B2282B" });
    // the forecast: one number for the next three days
    var cx = (xT + L.x1) / 2;
    G.fc = el("g", {}, G.h);
    el("line", { x1: xT, x2: L.x1, y1: Y(fT), y2: Y(fT), stroke: INK, "stroke-width": 3, "stroke-dasharray": "9 6" }, G.fc);
    el("circle", { cx: cx, cy: Y(fT), r: W ? 8 : 6.5, fill: "#FFFFFF", stroke: INK, "stroke-width": 2.5 }, G.fc);
    text(G.fc, cx, Y(fT) - (W ? 16 : 12), [W ? "AI forecast: highest flow of the next 3 days" : "AI forecast, next 3 days"], { "font-size": fs - 1, "font-weight": 700, "text-anchor": "middle", fill: INK });
    // the alert line: starts at the flood level, slides to the multiplier of the rule (scenes 3 and 5)
    G.alv = el("g", {}, G.h);
    G.alvLine = el("line", { x1: xT, x2: L.x1, y1: 0, y2: 0, stroke: INK, "stroke-width": 3 }, G.alv);
    G.alvLab = [text(G.alv, L.x1, 0, ["Alert line"], { "font-size": fs, "font-weight": 800, "text-anchor": "end", fill: INK }),
                text(G.alv, L.x1, 0, [W ? "One alert line for all regions" : "One line, all regions"], { "font-size": fs, "font-weight": 800, "text-anchor": "end", fill: INK }),
                text(G.alv, L.x1, 0, [W ? hi.name + " alert line" : hi.name + " line"], { "font-size": fs, "font-weight": 800, "text-anchor": "end", fill: BLUE })];
    // the decision, taken now, left of the Now line at the forecast's height
    var vw = W ? 196 : 124, vh = W ? 44 : 34, vx = xT - vw - (W ? 18 : 10), vy = Y(fT) - vh / 2;
    G.v = [pill(G.h, vx, vy, vw, vh, "No alert", GREY, "#FFFFFF"), pill(G.h, vx, vy, vw, vh, "Still no alert", GREY, "#FFFFFF"),
           pill(G.h, vx, vy, vw, vh, "Alert ✓", BLUE, "#DCE6F2")];
    var jp = jT; for (var j = jT; j < n; j++) if (obs[j] > obs[jp]) jp = j;
    G.miss = el("g", {}, G.h);
    el("circle", { cx: X(jp), cy: Y(obs[jp]), r: W ? 13 : 10, fill: RED, stroke: "#FFFFFF", "stroke-width": 3 }, G.miss);
    text(G.miss, X(jp) - 22, Y(obs[jp]) + 10, ["✗ Flood missed"], { "font-size": W ? 30 : 21, "font-weight": 800, "text-anchor": "end", fill: RED });
    G.hit = el("g", {}, G.h);
    el("circle", { cx: X(jp), cy: Y(obs[jp]), r: W ? 13 : 10, fill: BLUE, stroke: "#FFFFFF", "stroke-width": 3 }, G.hit);
    text(G.hit, X(jp) - 22, Y(obs[jp]) + 10, ["✓ Flood warned"], { "font-size": W ? 30 : 21, "font-weight": 800, "text-anchor": "end", fill: BLUE });
    // the explanation cards of scenes 1-3, over the quiet past week (wide) or below the chart (phones)
    var kx = W ? L.x0 + 10 : 14, ky = W ? L.y0 - 6 : L.y1 + fs + 26, kw = W ? 500 : L.W - 28, kh = W ? 92 : 104, r0 = W ? 36 : 30, r1 = W ? 70 : 58;
    G.k = [card(G.h, kx, ky, kw, kh, GREY, [[r0, fs, 700, INK, W ? "Simple rule: alert if the forecast" : "Simple rule: alert if the forecast"], [r1, fs, 700, INK, "reaches the flood level"]]),
           card(G.h, kx, ky, kw, kh, RED, [[r0 + (W ? 12 : 10), W ? 46 : 36, 800, RED, pct(Q.raw_pooled)], [r1 + (W ? 4 : 18), fs - 2, 400, INK, W ? "of floods missed by the simple rule, " + Q.years[0] + "–" + Q.years[1] : "of floods missed by the simple rule"]]),
           card(G.h, kx, ky, kw, kh, BLUE, [[r0 + (W ? 12 : 10), W ? 46 : 36, 800, BLUE, pct(S.loss_std) + " ✓"], [r1 + (W ? 4 : 18), fs - 2, 400, INK, W ? "missed: the highest line that kept past years within " + pct(A) : "missed: highest line within " + pct(A) + " in the past"]])];
    G.k.push(card(G.h, kx, ky, kw, kh, BLUE, [[r0 + (W ? 12 : 10), W ? 46 : 36, 800, BLUE, pct(hi.vg) + " ✓"], [r1 + (W ? 4 : 18), fs - 2, 400, INK, W ? "missed in the " + hi.name + ", at " + days(home.days_geo) + " alert days a year, not " + days(home.days_std) : hi.name + ": " + days(home.days_geo) + " alert days a year"]]));
    G.k2 = text(G.h, kx + kw - 14, ky + r0 + (W ? 12 : 10), ["price: more alerts"], { "font-size": fs - 2, "font-weight": 700, "text-anchor": "end", fill: GREY });
    G.k1 = text(G.h, kx + kw - 14, ky + r0 + (W ? 12 : 10), ["✗"], { "font-size": W ? 40 : 32, "font-weight": 800, "text-anchor": "end", fill: RED });
    // headlines, one per scene
    G.heads = HEAD[k].map(function (h, i) {
      var g = el("g", {}, svg), lines = typeof h === "string" ? [h] : h, sub = typeof SUB[k][i] === "string" ? [SUB[k][i]] : SUB[k][i];
      lines.forEach(function (s, j) { el("text", { x: L.W / 2, y: L.ty + j * (L.h1 + 6), "font-size": L.h1, "font-weight": 800, "text-anchor": "middle", fill: INK }, g).textContent = s; });
      var sy = L.ty + (lines.length - 1) * (L.h1 + 6) + L.h2 + 18;
      sub.forEach(function (s, j) { el("text", { x: L.W / 2, y: sy + j * (L.h2 + 6), "font-size": L.h2, "text-anchor": "middle", fill: "#5E5E5E" }, g).textContent = s; });
      return g;
    });
    draw(t);
  }
  function setLine(lam) {                                                 // move the alert line and its labels to lam
    var y = Y(lam), fs = L.fs, f = ease((fT - lam) / (fT - LGEO));   // labels above the line, below it once under the forecast
    G.alvLine.setAttribute("y1", y.toFixed(1)); G.alvLine.setAttribute("y2", y.toFixed(1));
    var ly = (y - 10 + f * (fs + 16)).toFixed(1);
    G.alvLab.forEach(function (g) { [].forEach.call(g.childNodes, function (e) { e.setAttribute("y", ly); }); });
  }
  function draw(tt) {
    t = tt;
    var s1 = SC[1], s2 = SC[2], s3 = SC[3], s4 = SC[4];
    // zoom: out to the map in scene 4, back to the river at the end of scene 5
    var zOut = ease((tt - s3 - 0.2) / 1.4), zIn = ease((tt - s4 - 4.2) / 1.4), hz = zOut - zIn;
    var s = 1 - 0.97 * hz, z = 4 - 3 * hz, p = G.P;
    G.h.setAttribute("transform", "translate(" + (p[0] * (1 - s)).toFixed(1) + "," + (p[1] * (1 - s)).toFixed(1) + ") scale(" + s.toFixed(4) + ")");
    vis(G.h, Math.max(1 - ease((tt - s3 - 0.6) / 1.0), ease((tt - s4 - 4.6) / 0.9)));
    G.map.setAttribute("transform", "translate(" + (p[0] * (1 - z)).toFixed(1) + "," + (p[1] * (1 - z)).toFixed(1) + ") scale(" + z.toFixed(4) + ")");
    vis(G.map, ease((tt - s3 - 0.2) / 1.0) * (1 - ease((tt - s4 - 4.4) / 0.9)));
    // scene 1: the past, the unknown future, the flood level, the forecast, the simple rule, the decision
    G.cobs.setAttribute("width", (X(jT) * lin((tt - 0.6) / 1.4) + 4).toFixed(1));
    vis(G.now, ease((tt - 1.9) / 0.4)); vis(G.shade, ease((tt - 2.2) / 0.5) * (1 - 0.65 * ease((tt - s1 - 0.8) / 0.6)));
    vis(G.unk, ease((tt - 2.4) / 0.5) * (1 - ease((tt - s1 - 0.6) / 0.4)));
    var known = ease((tt - s1 - 1.6) / 0.5);
    vis(G.zl[0], ease((tt - 1.4) / 0.5)); vis(G.zl[1], ease((tt - 2.4) / 0.5) * (1 - known)); vis(G.zl[2], known);
    vis(G.flv, ease((tt - 3.0) / 0.5)); vis(G.fc, ease((tt - 3.9) / 0.5));
    vis(G.k[0], ease((tt - 4.9) / 0.5) * (1 - ease((tt - s1 - 3.4) / 0.4)));
    vis(G.v[0], ease((tt - 6.2) / 0.4) * (1 - ease((tt - s2 - 0.6) / 0.4)));
    // scene 2: the next three days; the simple rule misses most floods
    G.cfc.setAttribute("width", (X(jT) + (L.x1 - X(jT) + 4) * lin((tt - s1 - 0.9) / 1.3)).toFixed(1));
    vis(G.miss, ease((tt - s1 - 2.6) / 0.4) * (1 - ease((tt - s4 - 7.6) / 0.4)));
    vis(G.k[1], ease((tt - s1 - 3.8) / 0.5) * (1 - ease((tt - s2 - 4.4) / 0.4))); vis(G.k1, ease((tt - s1 - 4.2) / 0.4) * (1 - ease((tt - s2 - 4.4) / 0.4)));
    // scene 3: the alert line appears at the flood level and slides down to the one line of standard CRC
    var lam = 1 - (1 - LSTD) * ease((tt - s2 - 1.4) / 2.6);
    lam = lam - (LSTD - LGEO) * ease((tt - s4 - 6.0) / 1.6);           // scene 5: down to the region's own line
    setLine(lam);
    vis(G.alv, ease((tt - s2 - 0.5) / 0.5));
    var lab1 = ease((tt - s2 - 4.2) / 0.4), lab2 = ease((tt - s4 - 5.8) / 0.4);
    vis(G.alvLab[0], 1 - lab1); vis(G.alvLab[1], lab1 * (1 - lab2)); vis(G.alvLab[2], lab2);
    var k2off = 1 - ease((tt - s4) / 0.3);
    vis(G.k[2], ease((tt - s2 - 4.4) / 0.5) * k2off); vis(G.k2, ease((tt - s2 - 5.6) / 0.5) * k2off);
    vis(G.k[3], ease((tt - s4 - 8.8) / 0.5));
    vis(G.v[1], ease((tt - s2 - 7.0) / 0.4) * (1 - ease((tt - s4 - 5.8) / 0.3)));
    // scene 4: the map of one line
    regs.forEach(function (r, i) {
      var c0 = mix(PALE, rgbOf(r.v), ease((tt - s3 - 1.4 - i * 0.06) / 0.6)), c = css(mix(c0, rgbOf(r.vg), ease((tt - s4 - 0.4 - i * 0.05) / 0.7)));
      if (G.regs[i].getAttribute("fill") !== c) G.regs[i].setAttribute("fill", c);
      if (G.outl[i]) vis(G.outl[i], ease((tt - s3 - 2.8) / 0.5) * (1 - ease((tt - s4 - 0.6) / 0.6)));
    });
    var maps = 1 - ease((tt - s4 - 4.0) / 0.5);
    vis(G.avg, ease((tt - s3 - 3.4) / 0.5) * maps); vis(G.rio, ease((tt - s3 - 4.8) / 0.5) * maps);
    var geo = ease((tt - s4 - 1.2) / 0.5);
    vis(G.avgS, 1 - geo); vis(G.avgG, geo); vis(G.rioS, 1 - geo); vis(G.rioG, geo);
    // scene 5, back at the river: the region's line lies below the forecast, so the alert goes out
    vis(G.v[2], ease((tt - s4 - 7.8) / 0.4)); vis(G.hit, ease((tt - s4 - 8.3) / 0.4));
    // headlines
    G.heads.forEach(function (g, i) {
      var a = ease((tt - SC[i] - 0.1) / 0.5), b = i + 1 < SC.length ? 1 - ease((tt - SC[i + 1] + 0.3) / 0.4) : 1;
      vis(g, i === 0 ? Math.min(b, ease((tt + 0.4) / 0.5)) : a * b);
    });
    var cur = 0; SC.forEach(function (s0, i) { if (tt >= s0 - 1e-6) cur = i; });
    btns.forEach(function (b, i) { if (i === cur) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
  }
  // playback; the scene buttons jump to a scene and play from there
  var playing = false, last = null, raf = null;
  function frame(ts) {
    if (!playing) return;
    if (last !== null) t = Math.min(T_END, t + (ts - last) / 1000);
    last = ts; draw(t);
    if (t >= T_END) { stop(); playBtn.textContent = "Replay"; return; }
    raf = requestAnimationFrame(frame);
  }
  function play() { if (t >= T_END) t = 0; playing = true; last = null; playBtn.textContent = "Pause"; raf = requestAnimationFrame(frame); }
  function stop() { playing = false; if (raf) cancelAnimationFrame(raf); raf = null; playBtn.textContent = "Play"; }
  playBtn.addEventListener("click", function () { if (playing) stop(); else play(); });
  btns.forEach(function (b, i) { b.addEventListener("click", function () { stop(); draw(SC[i]); play(); }); });
  window.__hero = { draw: function (x) { stop(); draw(x); }, SC: SC };
  build();
  var hm = /[#&]t=([0-9.]+)/.exec(location.hash); if (hm) { draw(+hm[1]); return; }
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches, started = false;
  if ("IntersectionObserver" in window && !reduce) {
    new IntersectionObserver(function (es, obs) {
      es.forEach(function (e) { if (e.isIntersecting && !started) { started = true; obs.disconnect(); play(); } });
    }, { threshold: 0.35 }).observe(svg);
  } else draw(T_END);
  if ("ResizeObserver" in window) {
    new ResizeObserver(function () { var w = svg.getBoundingClientRect().width; if (w && (w >= 760) !== mode) build(); }).observe(fig);
  }
})();
"""

STAGE_JS = r"""
(function () {
  "use strict";
  // The walk-through as one animation. Step 1: the gauges gather into one pooled calibration, standard CRC slides lambda
  // down to the largest value whose calibration risk stays within alpha, and the gauges return with their shares.
  // Steps 2-4: the gauges leave for their region panels, each region calibrates in turn, and they return with GeoCRC.
  var fig = document.getElementById("stagefig"); if (!fig) return;
  var P = JSON.parse(document.getElementById("payload").textContent), D = P.data, S = D.stage;
  var NS = "http://www.w3.org/2000/svg", A = S.alpha, LSTD = S.lam_std;
  var svg = fig.querySelector("svg.stage"), cap = fig.querySelector(".stagecap"), lab = fig.querySelector(".steplab");
  var playBtn = fig.querySelector(".play"), restartBtn = fig.querySelector(".restart"), scrub = fig.querySelector(".scrub");
  var grid = D.m_grid.map(function (d) { return d.lam; });
  var info = {}; D.m_reg.forEach(function (g) { info[g.series] = g; });
  var cur = {}; D.m_regcur.forEach(function (c) { (cur[c.series] = cur[c.series] || []).push(c.loss); });
  var risk = {}; D.m_regr.forEach(function (c) { risk[c.series] = c.loss; });
  var natCur = D.m_nat.map(function (c) { return c.loss; }), natR = D.m_natr.map(function (d) { return d.R; });
  var natYears = D.m_nat.map(function (c) { return c.year; });
  function riskAt(arr, lam) { var k = 0; for (var i = 0; i < grid.length; i++) if (grid[i] <= lam + 1e-9) k = i; return arr[k]; }
  var regs = S.regions.map(function (r, i) {
    var g = info[r.name];
    return { i: i, name: r.name, d: r.d, lam: g.lam, n: g.n_past, fail: g.fail_std, reject: riskAt(risk[r.name], LSTD) > A + 1e-9, gauges: [],
             lx: r.lx, ly: r.ly, lstd: g.loss_std, lgeo: g.loss_geo };
  });
  S.gauges.forEach(function (g, k) { regs[g[2]].gauges.push(k); });
  function byStd(a, b) { return (S.gauges[a][3] === null ? -1 : S.gauges[a][3]) - (S.gauges[b][3] === null ? -1 : S.gauges[b][3]); }
  regs.forEach(function (r) { r.gauges.sort(byStd); });
  var allG = S.gauges.map(function (g, k) { return k; }).sort(byStd);
  var WORDS = ["no", "one", "two", "three", "four", "five"];
  // timeline (seconds)
  var T1_IN = 1.4, T1_CURVES = 2.0, T1_IMAG = 3.6, T1_SLIDE = 4.8, T1_SLIDE_D = 2.0, T1_BACK = 7.4, T1_BACK_D = 1.3;
  var T_BIG_OUT = 10.6, T_HOLD = 11.4, T_OUT = 1.3, T_CAL0 = 13.8, T_STEP = 1.35, T_SLIDE = 0.65, T_BACK = 0.7;
  var T_END = T_CAL0 + regs.length * T_STEP + 1.6;
  function ease(x) { x = x < 0 ? 0 : x > 1 ? 1 : x; return x * x * (3 - 2 * x); }
  function hex(h) { return [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]; }
  var C0 = hex("#2B6CB0"), C1 = hex("#EDEDED"), C2 = hex("#B2182B"), WHITE = [255, 255, 255], NEUTRAL = hex("#BDBDBD");
  function rgbOf(v) {
    if (v === null) return WHITE;
    var a, b, f; if (v <= A) { a = C0; b = C1; f = v / A; } else { a = C1; b = C2; f = Math.min(1, (v - A) / (1 - A)); }
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  function mix(a, b, f) { return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]; }
  function css(c) { return "rgb(" + Math.round(c[0]) + "," + Math.round(c[1]) + "," + Math.round(c[2]) + ")"; }
  function lerp(p, q, f) { return [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f]; }
  var colStd = S.gauges.map(function (g) { return rgbOf(g[3]); }), colGeo = S.gauges.map(function (g) { return rgbOf(g[4]); });
  function el(tag, attrs, parent) {
    var e = document.createElementNS(NS, tag); for (var k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e;
  }
  function txt(e, s) { e.textContent = s; return e; }
  var L, dots, panels, outlines, hilite, big, t = 0, mode = null;
  function layout(cw) {
    var wide = cw >= 760, o = { wide: wide };
    if (wide) {
      o.W = 1200; o.cols = 4; o.pw = 134; o.ph = 118; o.gap = 6; o.fs = 11; o.tray = 16; o.sp = 3.2; o.rt = 1.35; o.rm = 2.4;
      o.px0 = 6; o.py0 = 6; o.mx = o.px0 + o.cols * (o.pw + o.gap) + 14; o.my = 6; o.mw = o.W - o.mx - 6;
    } else {
      o.W = 600; o.cols = 3; o.gap = 6; o.pw = (600 - 12 - 2 * o.gap) / 3; o.ph = 150; o.fs = 17; o.tray = 26; o.sp = 5; o.rt = 2.1; o.rm = 3.4;
      o.mx = 8; o.my = 6; o.mw = 584; o.px0 = 6;
    }
    o.ms = o.mw / S.w;
    var rows = Math.ceil(regs.length / o.cols);
    if (!wide) o.py0 = o.my + S.h * o.ms + 16;
    o.H = Math.ceil(Math.max(o.py0 + rows * (o.ph + o.gap), wide ? o.my + S.h * o.ms : 0) + 6);
    o.hh = o.fs + 8;
    o.G = { x0: 6, x1: o.pw - 6, y0: o.hh + 6, y1: o.ph - o.tray - 10 };                      // chart box of a region panel
    o.bw = o.cols * (o.pw + o.gap) - o.gap; o.bh = wide ? rows * (o.ph + o.gap) - o.gap : 460;    // the pooled panel
    o.btray = Math.ceil(S.gauges.length / Math.floor((o.bw - 12) / o.sp)) * o.sp + 6;
    o.tl = wide ? 44 : 64;                                                                  // timeline of the years
    o.BG = { x0: wide ? 46 : 70, x1: o.bw - 14, y0: o.hh + o.tl + 30, y1: o.bh - o.btray - (wide ? 48 : 70) };
    return o;
  }
  function X(G, lam) { return G.x0 + (Math.log(lam) - Math.log(0.1)) / (Math.log(5) - Math.log(0.1)) * (G.x1 - G.x0); }
  function Y(G, v) { return G.y1 - v * (G.y1 - G.y0); }
  function pathOf(arr, G) { var s = ""; for (var i = 0; i < grid.length; i++) s += (i ? "L" : "M") + X(G, grid[i]).toFixed(1) + "," + Y(G, arr[i]).toFixed(1); return s; }
  function chartFrame(g, G, ticks) {
    el("line", { x1: G.x0, x2: G.x0, y1: G.y0, y2: G.y1, stroke: "#9A9A9A", "stroke-width": 0.6 }, g);
    el("line", { x1: G.x0, x2: G.x1, y1: G.y1, y2: G.y1, stroke: "#9A9A9A", "stroke-width": 0.6 }, g);
    el("line", { x1: G.x0, x2: G.x1, y1: Y(G, A), y2: Y(G, A), stroke: "#B03A3A", "stroke-width": 0.9, "stroke-dasharray": "3 2" }, g);
    if (!ticks) return;
    var fs = L.fs - 1;
    [0.1, 0.2, 0.5, 1, 2, 5].forEach(function (v) {
      el("line", { x1: X(G, v), x2: X(G, v), y1: G.y1, y2: G.y1 + 4, stroke: "#9A9A9A", "stroke-width": 0.6 }, g);
      txt(el("text", { x: X(G, v), y: G.y1 + 6 + fs, "font-size": fs, "text-anchor": "middle", fill: "#555" }, g), String(v));
    });
    [[0, "0"], [A, "α = " + A], [1, "1"]].forEach(function (v) {
      txt(el("text", { x: G.x0 - 5, y: Y(G, v[0]) + fs * 0.35, "font-size": fs, "text-anchor": "end", fill: v[0] === A ? "#B03A3A" : "#555" }, g), v[1]);
    });
    txt(el("text", { x: (G.x0 + G.x1) / 2, y: G.y1 + 2 * fs + 12, "font-size": fs, "text-anchor": "middle", fill: "#333" }, g), "alert multiplier λ (lower: more alerts)");
    txt(el("text", { x: G.x0 - (L.wide ? 34 : 54), y: (G.y0 + G.y1) / 2, "font-size": fs, "text-anchor": "middle", fill: "#333",
                     transform: "rotate(-90 " + (G.x0 - (L.wide ? 34 : 54)) + " " + (G.y0 + G.y1) / 2 + ")" }, g), "share of floods not warned");
  }
  function build() {
    L = layout(svg.getBoundingClientRect().width || fig.clientWidth);
    mode = L.wide; svg.innerHTML = ""; svg.setAttribute("viewBox", "0 0 " + L.W + " " + L.H);
    var map = el("g", { transform: "translate(" + L.mx + "," + L.my + ") scale(" + L.ms + ")" }, svg);
    el("path", { d: S.land, fill: "#F2F2F2", stroke: "none" }, map);
    regs.forEach(function (r) {
      txt(el("title", {}, el("path", { d: r.d, fill: "#FAFAFA", stroke: "#B5B5B5", "stroke-width": 0.8, "vector-effect": "non-scaling-stroke" }, map)), r.name);
    });
    var tints = regs.map(function (r) { return r.fail ? el("path", { d: r.d, fill: "#F6D5D2", stroke: "none", opacity: 0 }, map) : null; });
    outlines = regs.map(function (r) {
      return r.fail ? el("path", { d: r.d, fill: "none", stroke: "#B3261E", "stroke-width": 2.8, "vector-effect": "non-scaling-stroke", opacity: 0 }, map) : null;
    });
    outlines.tints = tints;
    hilite = el("path", { d: "", fill: "none", stroke: "#262626", "stroke-width": 2.4, "vector-effect": "non-scaling-stroke", "pointer-events": "none" }, map);
    // the pooled calibration of standard CRC (step 1)
    var bx = L.px0, by = L.py0, BG = L.BG;
    var bg = el("g", { transform: "translate(" + bx + "," + by + ")" }, svg);
    el("rect", { x: 0.5, y: 0.5, width: L.bw - 1, height: L.bh - 1, rx: 5, fill: "#FFFFFF", stroke: "#BDBDBD" }, bg);
    el("rect", { x: 0.5, y: 0.5, width: L.bw - 1, height: L.hh + 4, rx: 5, fill: "#EDEDED" }, bg);
    txt(el("text", { x: 8, y: L.hh - 3, "font-size": L.fs + 1, "font-weight": 600, fill: "#333" }, bg), "Standard CRC: all " + regs.length + " regions pooled, water year " + S.year);
    chartFrame(bg, BG, true);
    // timeline: the past water years calibrate the lambda of the decision year
    var ny = natYears.length + 1, tx0 = BG.x0, tw = (BG.x1 - BG.x0) / ny, ty = L.hh + 8 + L.fs, th = L.fs + 8, fsy = L.fs - (L.wide ? 2 : 3);
    txt(el("text", { x: tx0, y: ty - 4, "font-size": L.fs - 1, fill: "#555" }, bg), "past water years: the history used for calibration");
    txt(el("text", { x: BG.x1, y: ty - 4, "font-size": L.fs - 1, "text-anchor": "end", "font-weight": 600, fill: "#1A1A1A" }, bg), "decision year");
    var boxes = natYears.map(function (y, j) {
      var r = el("rect", { x: tx0 + j * tw + 1, y: ty, width: tw - 2, height: th, rx: 2, fill: "#F2F2F2", stroke: "#D0D0D0", "stroke-width": 0.6 }, bg);
      var tt_ = txt(el("text", { x: tx0 + (j + 0.5) * tw, y: ty + th - 5, "font-size": fsy, "text-anchor": "middle", fill: "#9A9A9A" }, bg),
                    L.wide ? String(y) : "'" + String(y).slice(2));
      return { r: r, t: tt_ };
    });
    el("rect", { x: tx0 + (ny - 1) * tw + 1, y: ty, width: tw - 2, height: th, rx: 2, fill: "#FFFFFF", stroke: "#1A1A1A", "stroke-width": 1.2, "stroke-dasharray": "3 2" }, bg);
    txt(el("text", { x: tx0 + (ny - 0.5) * tw, y: ty + th - 5, "font-size": fsy, "font-weight": 600, "text-anchor": "middle", fill: "#1A1A1A" }, bg),
        L.wide ? String(S.year) : "'" + String(S.year).slice(2));
    var years = el("g", {}, bg);
    var ycurves = natCur.map(function (c) { return el("path", { d: pathOf(c, BG), fill: "none", stroke: "#9E9E9E", "stroke-width": 0.9, opacity: 0 }, years); });
    var imag = el("g", { opacity: 0 }, bg);
    el("line", { x1: BG.x0, x2: BG.x1, y1: Y(BG, 1), y2: Y(BG, 1), stroke: "#1A1A1A", "stroke-width": 1.4, "stroke-dasharray": "1.5 2.5" }, imag);
    txt(el("text", { x: BG.x1, y: Y(BG, 1) - 5, "font-size": L.fs, "text-anchor": "end", fill: "#1A1A1A" }, imag), "imagined year: every flood missed");
    el("path", { d: pathOf(natR, BG), fill: "none", stroke: "#1A1A1A", "stroke-width": 2.4 }, imag);
    var bmark = el("line", { y1: BG.y0, y2: BG.y1, stroke: "#7F7F7F", "stroke-width": 2, opacity: 0 }, bg);
    var bdot = el("circle", { r: L.wide ? 4 : 6, fill: "#1A1A1A", stroke: "#fff", "stroke-width": 1, opacity: 0 }, bg);
    var bread = el("text", { x: BG.x0 + 10, y: Y(BG, 0.8), "font-size": L.fs + 2, "font-weight": 600, fill: "#1A1A1A", opacity: 0 }, bg);
    el("rect", { x: 4, y: L.bh - L.btray - 6, width: L.bw - 8, height: L.btray + 2, rx: 2, fill: "#F7F7F7" }, bg);
    var pcols = Math.floor((L.bw - 12) / L.sp), pool = {};
    allG.forEach(function (k, j) { pool[k] = [bx + 7 + (j % pcols) * L.sp + L.sp / 2, by + L.bh - L.btray - 4 + Math.floor(j / pcols) * L.sp + L.sp / 2]; });
    big = { g: bg, ycurves: ycurves, boxes: boxes, imag: imag, mark: bmark, dot: bdot, read: bread };
    // the region panels (steps 3-4)
    panels = regs.map(function (r, i) {
      var px = L.px0 + (i % L.cols) * (L.pw + L.gap), py = L.py0 + Math.floor(i / L.cols) * (L.ph + L.gap), G = L.G;
      var g = el("g", { transform: "translate(" + px + "," + py + ")", class: "spanel", opacity: 0 }, svg);
      txt(el("title", {}, g), r.name + ": λ = " + r.lam.toFixed(2) + " for water year " + S.year + ", from " + r.n + " past years with floods (standard λ = " + LSTD.toFixed(2) + ")");
      var box = el("rect", { x: 0.5, y: 0.5, width: L.pw - 1, height: L.ph - 1, rx: 4, fill: "#FFFFFF", stroke: "#DADADA", "stroke-width": 1 }, g);
      var head = el("rect", { x: 0.5, y: 0.5, width: L.pw - 1, height: L.hh, rx: 4, fill: "#F2F2F2" }, g);
      var name = el("text", { x: 5, y: L.hh - 6, "font-size": L.fs, "font-weight": 600, fill: "#333333" }, g);
      name.textContent = r.name.length > (L.wide ? 20 : 18) ? r.name.replace("Great Lakes-St Lawrence", "Great Lakes-St Lawr.").replace("Newfoundland-Labrador", "Newfoundland-Labr.").replace("Mississippi-Missouri", "Mississippi-Miss.") : r.name;
      var lamt = el("text", { x: G.x0 + 4, y: G.y0 + L.fs - 1, "font-size": L.fs - 0.5, fill: "#333333" }, g);
      chartFrame(g, G, false);
      (cur[r.name] || []).forEach(function (c) { el("path", { d: pathOf(c, G), fill: "none", stroke: "#9E9E9E", "stroke-width": 0.7, opacity: 0.6 }, g); });
      el("line", { x1: X(G, LSTD), x2: X(G, LSTD), y1: G.y0, y2: G.y1, stroke: "#7F7F7F", "stroke-width": 1, "stroke-dasharray": "4 2.5" }, g);
      el("path", { d: pathOf(risk[r.name], G), fill: "none", stroke: "#1A1A1A", "stroke-width": 1.6 }, g);
      var mark = el("line", { y1: G.y0, y2: G.y1, stroke: "#1F4E99", "stroke-width": 2 }, g);
      var dot = el("circle", { r: L.wide ? 2.6 : 3.6, fill: "#1F4E99", stroke: "#FFFFFF", "stroke-width": 0.8 }, g);
      el("rect", { x: 4, y: L.ph - L.tray - 6, width: L.pw - 8, height: L.tray + 2, rx: 2, fill: "#F7F7F7" }, g);
      g.addEventListener("mouseenter", function () { hilite.setAttribute("d", r.d); });
      g.addEventListener("mouseleave", function () { hilite.setAttribute("d", ""); });
      var cols = Math.floor((L.pw - 12) / L.sp);
      r.slot = {};
      r.gauges.forEach(function (k, j) { r.slot[k] = [px + 7 + (j % cols) * L.sp + L.sp / 2, py + L.ph - L.tray - 4 + Math.floor(j / cols) * L.sp + L.sp / 2]; });
      return { g: g, box: box, head: head, name: name, lamt: lamt, mark: mark, dot: dot };
    });
    var gd = el("g", { "pointer-events": "none" }, svg);
    dots = S.gauges.map(function (gg, k) {
      return { c: el("circle", { r: L.rm, stroke: "#4D4D4D", "stroke-width": 0.35 }, gd), map: [L.mx + gg[0] * L.ms, L.my + gg[1] * L.ms],
               pool: pool[k], tray: regs[gg[2]].slot[k], ri: gg[2], k: k, last: "" };
    });
    var lg = el("g", { "pointer-events": "none" }, svg), failed = regs.filter(function (r) { return r.fail; });
    var xs = failed.map(function (r) { return r.lx; }).sort(function (a, b) { return a - b; });
    labels = failed.map(function (r) {
      var x = L.mx + r.lx * L.ms, y = L.my + r.ly * L.ms, west = r.lx === xs[0], anc = west ? "end" : "start", dx = west ? -10 : 10;
      var g = el("g", { opacity: 0 }, lg), fs = L.fs + 2;
      var a = { x: x + dx, "text-anchor": anc, "font-size": fs, "stroke-linejoin": "round" };
      var n1 = txt(el("text", Object.assign({ y: y - 2, "font-weight": 700, stroke: "#fff", "stroke-width": 4, fill: "none" }, a), g), r.name);
      var n2 = txt(el("text", Object.assign({ y: y - 2, "font-weight": 700, fill: "#1A1A1A" }, a), g), r.name);
      var v1 = el("text", Object.assign({ y: y + fs + 1, stroke: "#fff", "stroke-width": 4, fill: "none" }, a), g);
      var v2 = el("text", Object.assign({ y: y + fs + 1, "font-weight": 600, fill: "#B3261E" }, a), g);
      return { r: r, g: g, v: [v1, v2] };
    });
    var sx = L.mx + 8, sy = L.my + S.h * L.ms - (L.wide ? 70 : 96), sw = L.wide ? 250 : 330, sh = L.wide ? 60 : 86;
    summary = el("g", { opacity: 0 }, lg);
    el("rect", { x: sx, y: sy, width: sw, height: sh, rx: 5, fill: "#FFFFFF", stroke: "#BDBDBD", opacity: 0.95 }, summary);
    summary.l = [0, 1, 2].map(function (j) {
      return el("text", { x: sx + 10, y: sy + (L.fs + 4) * (j + 1) + 2, "font-size": L.fs + 1, "font-weight": j ? 400 : 700, fill: "#1A1A1A" }, summary);
    });
    draw(t);
  }
  var labels = [], summary = null;
  function setCap(step, text) {
    if (lab.textContent !== step) lab.textContent = step;
    if (cap.textContent !== text) cap.textContent = text;
  }
  function vis(e, o) { e.setAttribute("opacity", o.toFixed(3)); e.style.visibility = o > 0.001 ? "visible" : "hidden"; }
  function draw(tt) {
    t = tt;
    for (var n = 0; n < dots.length; n++) {
      var d = dots[n], ri = d.ri, k = d.k;
      var f1 = ease((tt - T1_IN - ri * 0.04 - (k % 9) * 0.012) / 1.3), f2 = ease((tt - T1_BACK - (k % 11) * 0.025) / T1_BACK_D);
      var f3 = ease((tt - T_HOLD - ri * 0.06 - (k % 9) * 0.012) / T_OUT), f4 = ease((tt - (T_CAL0 + ri * T_STEP + T_SLIDE + (k % 7) * 0.02)) / T_BACK);
      var p = d.map, c = NEUTRAL, rr = L.rm;
      if (f1 > 0) { p = lerp(d.map, d.pool, f1); rr = L.rm + (L.rt - L.rm) * f1; }
      if (f2 > 0) { p = lerp(d.pool, d.map, f2); rr = L.rt + (L.rm - L.rt) * f2; c = mix(NEUTRAL, colStd[k], f2); }
      if (f3 > 0) { p = lerp(d.map, d.tray, f3); rr = L.rm + (L.rt - L.rm) * f3; c = colStd[k]; }
      if (f4 > 0) { p = lerp(d.tray, d.map, f4); rr = L.rt + (L.rm - L.rt) * f4; c = mix(colStd[k], colGeo[k], f4); }
      var col = css(c), key = p[0].toFixed(1) + p[1].toFixed(1) + col + rr.toFixed(2);
      if (key !== d.last) { d.c.setAttribute("cx", p[0].toFixed(1)); d.c.setAttribute("cy", p[1].toFixed(1)); d.c.setAttribute("r", rr.toFixed(2)); d.c.setAttribute("fill", col); d.last = key; }
    }
    // step 1: the pooled panel
    vis(big.g, ease((tt - 0.9) / 0.5) * (1 - ease((tt - T_BIG_OUT) / 0.6)));
    big.ycurves.forEach(function (c, j) {
      var f = ease((tt - T1_CURVES - j * 0.09) / 0.35);
      c.setAttribute("opacity", (0.75 * f).toFixed(2));
      big.boxes[j].r.setAttribute("fill", f > 0.5 ? "#BDBDBD" : "#F2F2F2"); big.boxes[j].t.setAttribute("fill", f > 0.5 ? "#1A1A1A" : "#9A9A9A");
    });
    vis(big.imag, ease((tt - T1_IMAG) / 0.6));
    var fs = ease((tt - T1_SLIDE) / T1_SLIDE_D), lam1 = Math.exp(Math.log(5) + (Math.log(LSTD) - Math.log(5)) * fs), R1 = riskAt(natR, lam1), on1 = tt >= T1_SLIDE ? 1 : 0;
    var BG = L.BG, x1 = X(BG, lam1);
    big.mark.setAttribute("x1", x1.toFixed(1)); big.mark.setAttribute("x2", x1.toFixed(1)); vis(big.mark, on1);
    big.dot.setAttribute("cx", x1.toFixed(1)); big.dot.setAttribute("cy", Y(BG, R1).toFixed(1)); vis(big.dot, on1);
    big.read.textContent = "λ = " + lam1.toFixed(2) + ":  calibration risk " + R1.toFixed(2) + (R1 <= A + 1e-9 ? " ≤ α" : " > α"); vis(big.read, on1);
    big.read.setAttribute("fill", R1 <= A + 1e-9 ? "#1A1A1A" : "#B3261E");
    // steps 3-4: the region panels
    var show = ease((tt - T_BIG_OUT - 0.4) / 0.6), active = -1;
    regs.forEach(function (r, i) {
      var p = panels[i], ts = T_CAL0 + i * T_STEP, f = ease((tt - ts) / T_SLIDE), G = L.G;
      vis(p.g, show);
      var lam = Math.exp(Math.log(LSTD) + (Math.log(r.lam) - Math.log(LSTD)) * f), x = X(G, lam);
      p.mark.setAttribute("x1", x.toFixed(1)); p.mark.setAttribute("x2", x.toFixed(1)); p.mark.setAttribute("opacity", tt >= ts ? 1 : 0);
      p.dot.setAttribute("cx", x.toFixed(1)); p.dot.setAttribute("cy", Y(G, riskAt(risk[r.name], lam)).toFixed(1)); p.dot.setAttribute("opacity", tt >= ts ? 1 : 0);
      var done = tt >= ts + T_SLIDE;
      p.head.setAttribute("fill", done ? "#DCE6F2" : (r.reject && show > 0.5 ? "#F6D5D2" : "#F2F2F2"));
      var tc = done ? "#1F4E99" : (r.reject && show > 0.5 ? "#B3261E" : "#333333");
      p.name.setAttribute("fill", tc); p.lamt.setAttribute("fill", done || f > 0 ? "#1F4E99" : "#555555");
      p.lamt.textContent = "λ = " + lam.toFixed(2) + (done ? " ✓" : "");
      var on = tt >= ts && tt < ts + T_STEP; if (on) active = i;
      p.box.setAttribute("stroke", on ? "#1A1A1A" : "#DADADA"); p.box.setAttribute("stroke-width", on ? 1.6 : 1);
      if (outlines[i]) {
        var o = ease((tt - T1_BACK - 0.9) / 0.5) * (1 - ease((tt - (ts + T_SLIDE + T_BACK * 0.8)) / 0.4));
        outlines[i].setAttribute("opacity", o.toFixed(2)); outlines.tints[i].setAttribute("opacity", (0.75 * o).toFixed(2));
      }
    });
    labels.forEach(function (b) {
      var ts = T_CAL0 + b.r.i * T_STEP, back = ts + T_SLIDE + T_BACK, inStd = ease((tt - T1_BACK - 0.9) / 0.5);
      var geo = tt >= back, s = geo ? b.r.lstd.toFixed(3) + " → " + b.r.lgeo.toFixed(3) : b.r.lstd.toFixed(3) + " > α";
      b.v.forEach(function (e, j) { if (e.textContent !== s) e.textContent = s; if (j) e.setAttribute("fill", geo ? "#1F4E99" : "#B3261E"); });
      vis(b.g, tt < T_HOLD + 0.2 ? inStd : (geo ? ease((tt - back) / 0.4) : 1 - ease((tt - T_HOLD - 0.2) / 0.5)));
    });
    var endT = T_CAL0 + regs.length * T_STEP, sStd = ease((tt - T1_BACK - 0.9) / 0.5) * (1 - ease((tt - T_HOLD) / 0.5)), sGeo = ease((tt - endT) / 0.5);
    var sl = sGeo > 0 ? ["GeoCRC, 2007–2018", "pooled share not warned " + S.loss_geo.toFixed(3) + " ≤ α", "no region significantly above α"]
                      : ["Standard CRC, 2007–2018", "pooled share not warned " + S.loss_std.toFixed(3) + " ≤ α", WORDS[S.fail_std] + " regions significantly above α"];
    summary.l.forEach(function (e, j) { if (e.textContent !== sl[j]) e.textContent = sl[j]; });
    summary.l[2].setAttribute("fill", sGeo > 0 ? "#1F4E99" : "#B3261E");
    vis(summary, Math.max(sStd, sGeo));
    // captions
    var l2 = LSTD.toFixed(2);
    if (tt < T1_CURVES) setCap("Step 1", "The λ of water year " + S.year + " is set from history only. Standard CRC pools all regions and calibrates on the past water years " + natYears[0] + "–" + natYears[natYears.length - 1] + ".");
    else if (tt < T1_IMAG) setCap("Step 1", "Each past water year gives one curve: its share of floods not warned at each λ. A lower λ means more alerts.");
    else if (tt < T1_SLIDE) setCap("Step 1", "Water year " + S.year + " is still unknown, so it counts as one more year with every flood missed. The average of all curves is the calibration risk.");
    else if (tt < T1_BACK) setCap("Step 1", "Standard CRC takes the largest λ whose calibration risk stays within α: λ = " + l2 + ", one value for every region.");
    else if (tt < T_HOLD) setCap("Step 2", "Repeated every year from the years before it, standard CRC keeps the pooled loss of 2007–2018 within α, but " + WORDS[S.fail_std] + " regions are significantly above it (red, with their shares of floods not warned).");
    else if (tt < T_CAL0) setCap("Step 3", "GeoCRC repeats the calibration within each region, from only that region's past years with floods. A red header: its own history rejects λ = " + l2 + ".");
    else if (active >= 0) { var r = regs[active];
      setCap("Step 3", r.name + ": λ moves from " + l2 + " to " + r.lam.toFixed(2) + (r.lam < LSTD ? ", more alerts" : r.lam > LSTD ? ", fewer alerts" : "") + ". This is the largest λ whose calibration risk, from " + r.n + " past years, stays within α. Its gauges return to the map."); }
    else setCap("Step 4", "The map, rebuilt from " + regs.length + " regional calibrations. No region is significantly above α, at " + S.days_geo.toFixed(1) + " against " + S.days_std.toFixed(1) + " days on alert per basin-year.");
    scrub.value = Math.round(tt / T_END * 1000);
  }
  // playback
  var playing = false, last = null, raf = null;
  function frame(ts) {
    if (!playing) return;
    if (last !== null) t = Math.min(T_END, t + (ts - last) / 1000);
    last = ts; draw(t);
    if (t >= T_END) { stop(); playBtn.textContent = "Replay"; playBtn.setAttribute("aria-label", "Replay"); return; }
    raf = requestAnimationFrame(frame);
  }
  function play() { if (t >= T_END) t = 0; playing = true; last = null; playBtn.textContent = "Pause"; playBtn.setAttribute("aria-label", "Pause"); raf = requestAnimationFrame(frame); }
  function stop() { playing = false; if (raf) cancelAnimationFrame(raf); raf = null; playBtn.textContent = "Play"; playBtn.setAttribute("aria-label", "Play"); }
  playBtn.addEventListener("click", function () { if (playing) stop(); else play(); });
  restartBtn.addEventListener("click", function () { stop(); draw(0); play(); });
  scrub.addEventListener("input", function () { stop(); draw(+scrub.value / 1000 * T_END); });
  build();
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches, started = false;
  if ("IntersectionObserver" in window && !reduce) {
    new IntersectionObserver(function (es, obs) {
      es.forEach(function (e) { if (e.isIntersecting && !started) { started = true; obs.disconnect(); play(); } });
    }, { threshold: 0.35 }).observe(svg);
  }
  if ("ResizeObserver" in window) {
    new ResizeObserver(function () { var w = svg.getBoundingClientRect().width; if (w && (w >= 760) !== mode) build(); }).observe(fig);
  }
})();
"""

if __name__ == "__main__":
    main()
