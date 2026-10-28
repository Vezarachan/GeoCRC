"""Supplementary Figure S1 (in Section S2 since 2026-10-28; draft 2026-10-20): the three hazards and their regions,
plus the supplementary table of the flood regions.

Each case uses a citable partition, fixed before calibration and defined without the labels:
  a flood       17 HydroBASINS level-3 regions with at least ten study basins (Lehner & Grill 2013), numbered on
                the map; names, IDs, areas and gauges in the supplementary table written below;
  b wildfire     9 Geographic Area Coordination Centers (NIFC);
  c earthquake   the West / CEUS ground-motion regions of the USGS NSHM 2014/2018 (Petersen et al. 2020).

Inputs (all registered in data/MANIFEST.md):
- $REGIMECRC_DATA/caravan/hydrobasins/hybas_{na,ar}_lev03_v1c.shp (D003);
- EXP-004/sample/gacc/nifc_gacc_boundaries_simplified.geojson (D004, simplified copy);
- $REGIMECRC_DATA/eq_dyfi/aux/nshm2014-2018_wus-ceus-boundary.geojson (D001c, via EXP-001 run.wus_polygon);
- data/processed/eq_dyfi_boxes_conus_m4.5.parquet (D001b, via EXP-001 run.load);
- per-region counts: EXP-003 fl8_q2pred_basins.csv, EXP-004 units.csv, EXP-001 units.csv.

Gauges are drawn from $REGIMECRC_DATA/caravan/basins.csv; fire locations are not drawn (21,199 points add nothing).
House style (figstyle): Aptos, 9 pt panel headings, 7 pt body, 6.5 pt floor at 180 mm; scale bar on every map.

Outputs:
- figures/figS_regions.{pdf,png} (label fig:regions);
- manuscript/tables/tabS_flood-regions.tex;
- experiments/EXP-005-risk-budget/regions_flood.csv.

    REGIMECRC_DATA=<data root> python fig_regions.py
"""
import os
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP1, EXP3, EXP4 = (ROOT / "experiments" / n for n in ("EXP-001-earthquake-ipe", "EXP-003-flood-lstm", "EXP-004-fpa-fod"))
sys.path[:0] = [str(EXP1), str(ROOT / "src")]
import run as EQ                                                     # noqa: E402  (EXP-001: events, NSHM polygon)

DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
OUT = ROOT / "figures"
TABLE = ROOT / "manuscript" / "tables" / "tabS_flood-regions.tex"

from regimecrc.figstyle import style, head_font, head_dx, BODY_PT, SMALL_PT   # noqa: E402
style()
PASTEL = ["#CFE0EE", "#F3DDBB", "#D5E8CF", "#E7D4E8", "#F4E3A5", "#D9D9D9"]   # partition fills, neighbours differ
LAND_OUT = "#F2F2F2"                                                          # land outside the study regions
TXT, SUB = "#262626", "#5E5E5E"
NA_ALBERS = "+proj=aea +lat_0=40 +lon_0=-96 +lat_1=20 +lat_2=60 +x_0=0 +y_0=0 +datum=NAD83 +units=m +no_defs"
CONUS_ALBERS = "EPSG:5070"
CONUS_BOX = box(-125.5, 24.0, -66.0, 50.0)
HALO = [pe.withStroke(linewidth=1.6, foreground="white")]

FLOOD_NAMES = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie",
               "7030008720": "California", "7030014930": "Columbia", "7030073620": "Great Basin",
               "7030008710": "Colorado River", "7030049270": "Rio Grande", "7030022240": "Nelson-Saskatchewan",
               "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri", "7030046750": "Lower Mississippi",
               "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence", "7030038340": "US Northeast",
               "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
GACC_NAMES = {"ONCC": "N. California", "OSCC": "S. California", "NWCC": "Northwest", "NRCC": "N. Rockies",
              "GBCC": "Great Basin", "SWCC": "Southwest", "RMCC": "Rocky Mountain", "EACC": "Eastern Area",
              "SACC": "Southern Area"}

W, H = 180.0, 122.0  # mm: flood with its name key on the left, wildfire and earthquake on the right; notes in the caption
fig = plt.figure(figsize=(W / 25.4, H / 25.4))


def ax_mm(x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def T(x, y, s, **kw):
    kw.setdefault("va", "top")
    return fig.text(x / W, 1 - y / H, s, **kw)


def colour_partition(gdf):
    """Greedy graph colouring: regions that touch get different pastel fills."""
    geoms = gdf.geometry.buffer(2000).values
    cols = []
    for i, g in enumerate(geoms):
        used = {cols[j] for j in range(i) if g.intersects(geoms[j])}
        cols.append(next(c for c in PASTEL if c not in used))
    return cols


def panel_title(x, y, letter, text):
    """House heading: bold letter, regular title, both 9 pt (figstyle.head_font)."""
    from matplotlib.transforms import offset_copy
    t = T(x, y, letter, fontproperties=head_font(True), color=TXT)
    fig.text(x / W, 1 - y / H, text, fontproperties=head_font(False), color=TXT, va="top",
             transform=offset_copy(fig.transFigure, fig=fig, x=head_dx(), units="points"))
    return t


def scalebar(ax, x, y, km, unit=1000.0):
    """Scale bar of `km` kilometres at axes fraction (x, y), for a projected map in metres."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bx, by = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    ax.plot([bx, bx + km * unit], [by, by], color=TXT, lw=1.2, solid_capstyle="butt", zorder=7)
    ax.text(bx + km * unit / 2, by + 0.012 * (y1 - y0), f"{km:,} km", size=SMALL_PT, ha="center", va="bottom", color=TXT,
            zorder=7)


# ================================================================ a flood
hyb = pd.concat([gpd.read_file(DATA / "caravan" / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
hyb["HYBAS_ID"] = hyb.HYBAS_ID.astype(str)
hyb = gpd.GeoDataFrame(hyb, crs="EPSG:4326").to_crs(NA_ALBERS)
hyb["geometry"] = hyb.geometry.simplify(2500)
study = hyb[hyb.HYBAS_ID.isin(FLOOD_NAMES)].copy()
other = hyb[~hyb.HYBAS_ID.isin(FLOOD_NAMES)]
gauges = pd.read_csv(EXP3 / "fl8_q2pred_basins.csv", dtype={"region": str}).region.value_counts()
assert gauges.sum() == 1207 and set(gauges.index) == set(FLOOD_NAMES)
study["n"] = study.HYBAS_ID.map(gauges)
study["rp"] = study.geometry.representative_point()
study["rp_x"] = [pt.x for pt in study.rp]
study = study.sort_values("rp_x").reset_index(drop=True)                      # numbered west to east
study["num"] = np.arange(1, len(study) + 1)
study["fill"] = colour_partition(study)

panel_title(2, 2, "a", "Flood: 17 HydroBASINS regions")
ax = ax_mm(2, 8, 86, 84)
x0, y0, x1, y1 = study.total_bounds
pad = 0.04 * (x1 - x0)
ax.set_xlim(x0 - pad, x1 + pad); ax.set_ylim(y0 - pad, y1 + pad); ax.set_aspect("equal"); ax.axis("off")
clipbox = box(x0 - 2 * pad, y0 - 2 * pad, x1 + 2 * pad, y1 + 2 * pad)
other.clip(clipbox).plot(ax=ax, color=LAND_OUT, edgecolor="white", lw=0.4)
study.plot(ax=ax, color=study["fill"], edgecolor="white", lw=0.7)
for _, r in study.iterrows():
    ax.text(r.rp.x, r.rp.y, str(r.num), size=BODY_PT, weight="bold", ha="center", va="center", color=TXT,
            path_effects=HALO, zorder=6)
bas = pd.read_csv(DATA / "caravan" / "basins.csv", dtype={"region": str})
bas = bas[bas.region.isin(FLOOD_NAMES)]
gp = gpd.GeoSeries(gpd.points_from_xy(bas.gauge_lon, bas.gauge_lat), crs="EPSG:4326").to_crs(NA_ALBERS)
ax.scatter(gp.x, gp.y, s=0.5, color="#4D4D4D", alpha=0.55, lw=0, zorder=4)
scalebar(ax, 0.06, 0.04, 1000)
key = study.assign(name=study.HYBAS_ID.map(FLOOD_NAMES))[["num", "name"]].to_numpy()
for i, (num, name) in enumerate(key):                                         # name key in two columns
    col, row = divmod(i, 9)
    T(4 + 44 * col, 94 + 3.1 * row, f"{num}", size=SMALL_PT, weight="bold", color=TXT, ha="right")
    T(5.5 + 44 * col, 94 + 3.1 * row, name, size=SMALL_PT, color=TXT)

# the appendix table: number, name, HydroBASINS ID, area, gauges (same order as the map)
tab = study[["num", "HYBAS_ID", "SUB_AREA", "n"]].assign(name=study.HYBAS_ID.map(FLOOD_NAMES))
tab = tab[["num", "name", "HYBAS_ID", "SUB_AREA", "n"]].rename(
    columns={"num": "no", "name": "region", "HYBAS_ID": "hybas_id", "SUB_AREA": "area_km2", "n": "study_gauges"})
tab.to_csv(HERE / "regions_flood.csv", index=False)
rows = "\n".join(f"{r.no} & {r.region} & {r.hybas_id} & {r.area_km2 / 1000:,.0f} & {r.study_gauges:,}\\\\"
                 for r in tab.itertuples())
TABLE.parent.mkdir(parents=True, exist_ok=True)
TABLE.write_text(
    "% written by experiments/EXP-005-risk-budget/fig_regions.py; regions numbered from west to east\n"
    "\\begin{table}[ht]\n\\centering\n"
    "\\caption{The 17 flood regions: HydroBASINS level-3 regions \\citep{lehner2013global} that contain at least "
    "ten study basins, numbered from west to east.}\\label{tab:flood-regions}\n"
    "\\begin{tabular}{rlrrr}\n\\toprule\n"
    "No. & Region & HydroBASINS ID & Area (1,000 km$^2$) & Study gauges\\\\\n\\midrule\n"
    f"{rows}\n\\midrule\n & All regions & & {tab.area_km2.sum() / 1000:,.0f} & {tab.study_gauges.sum():,}\\\\\n"
    "\\bottomrule\n\\end{tabular}\n\\end{table}\n")

# ================================================================ b wildfire
gacc = gpd.read_file(EXP4 / "sample" / "gacc" / "nifc_gacc_boundaries_simplified.geojson")
gacc = gacc[gacc.GACCAbbreviation != "AICC"].copy()
gacc["geometry"] = gacc.geometry.make_valid().intersection(CONUS_BOX)
gacc = gacc.to_crs(CONUS_ALBERS)
gacc["geometry"] = gacc.geometry.simplify(2000)
units4 = pd.read_csv(EXP4 / "units.csv")
units4 = units4[(units4.scheme == "RegimeCRC (GACC)") & (units4.alpha == 0.25) & (units4.FIRE_YEAR >= 2015)]
large = units4.groupby("gacc").n_large.sum()
assert large.sum() == 21199
gacc["n"] = gacc.GACCAbbreviation.map(large)
gacc = gacc.reset_index(drop=True)
gacc["fill"] = colour_partition(gacc)

panel_title(92, 2, "b", "Wildfire: 9 Geographic Area Coordination Centers")
axb = ax_mm(92, 9, 86, 44)
gacc.plot(ax=axb, color=gacc["fill"], edgecolor="white", lw=0.7)
gx0, gy0, gx1, gy1 = gacc.total_bounds
XLIM = (gx0 - 0.11 * (gx1 - gx0), gx1 + 0.01 * (gx1 - gx0))                 # Pacific room for labels; same in b, c
axb.set_xlim(*XLIM); axb.set_ylim(gy0, gy1); axb.set_aspect("equal"); axb.axis("off")
OFFSHORE = {"ONCC": (-560e3, 40e3), "OSCC": (-520e3, -170e3)}                # labels outside the narrow CA areas
for _, r in gacc.iterrows():
    p = r.geometry.representative_point()
    lab = f"{GACC_NAMES[r.GACCAbbreviation]}\n{r.n:,}"
    if r.GACCAbbreviation in OFFSHORE:
        dx, dy = OFFSHORE[r.GACCAbbreviation]
        axb.annotate(lab, xy=(p.x, p.y), xytext=(p.x + dx, p.y + dy), size=SMALL_PT, ha="center", va="center", color=TXT,
                     linespacing=1.05, arrowprops=dict(arrowstyle="-", lw=0.5, color=SUB))
    else:
        axb.text(p.x, p.y, lab, size=SMALL_PT, ha="center", va="center", color=TXT, linespacing=1.05, path_effects=HALO)
scalebar(axb, 0.02, 0.06, 500)

# ================================================================ c earthquake
boxes = EQ.load()
ev = boxes.groupby("event").agg(lon=("ev_lon", "first"), lat=("ev_lat", "first"), mag=("mag", "first"),
                                time=("time", "first"), place=("place", "first")).reset_index()
ev["region"] = EQ.west_ceus(ev.lon.to_numpy(), ev.lat.to_numpy())
u1 = pd.read_csv(EXP1 / "units.csv")
deferred = set(u1[(u1.scheme == "RegimeCRC (NSHM)") & u1.lam.isna()].event)
scored = set(u1.event)
ev["kind"] = np.where(ev.event.isin(deferred), "deferred", np.where(ev.event.isin(scored), "scored", "calibration"))
print("earthquake events:", len(ev), ev.groupby(["region", "kind"]).size().to_dict())
pts = gpd.GeoDataFrame(ev, geometry=gpd.points_from_xy(ev.lon, ev.lat), crs="EPSG:4326").to_crs(CONUS_ALBERS)
conus = gpd.GeoDataFrame(geometry=[gacc.to_crs("EPSG:4326").union_all()], crs="EPSG:4326")
west_poly = gpd.GeoDataFrame(geometry=[EQ.wus_polygon("2018")], crs="EPSG:4326")
west = conus.overlay(west_poly, how="intersection").to_crs(CONUS_ALBERS)
ceus = conus.overlay(west_poly, how="difference").to_crs(CONUS_ALBERS)
line = gpd.read_file(DATA / "eq_dyfi" / "aux" / "nshm2014-2018_wus-ceus-boundary.geojson").to_crs(CONUS_ALBERS)

panel_title(92, 58, "c", "Earthquake: two NSHM ground-motion regions")
axc = ax_mm(92, 65, 86, 44)
west.plot(ax=axc, color=PASTEL[1], edgecolor="none")
ceus.plot(ax=axc, color=PASTEL[0], edgecolor="none")
for geom in line.geometry:
    for part in getattr(geom, "geoms", [geom]):
        lx, ly = part.xy
        axc.plot(lx, ly, color="#4D4D4D", lw=0.8, ls=(0, (3, 1.5)), zorder=3)
axc.set_xlim(*XLIM); axc.set_ylim(gy0, gy1); axc.set_aspect("equal"); axc.axis("off")
size = lambda m: 2.0 + (m - 4.5) * 9.0                                         # marker area by magnitude
for kind, kw in (("calibration", dict(facecolors="none", edgecolors="#333333", linewidths=0.5)),
                 ("scored", dict(facecolors="#333333", edgecolors="white", linewidths=0.3)),
                 ("deferred", dict(facecolors="none", edgecolors="#B3261E", linewidths=0.9))):
    d = pts[pts.kind == kind]
    axc.scatter(d.geometry.x, d.geometry.y, s=size(d.mag) * (1.6 if kind == "deferred" else 1), zorder=4,
                marker="X" if kind == "deferred" else "o", **kw)
counts = ev.groupby("region").kind.value_counts().unstack(fill_value=0)
n_west, n_ceus = (int(counts.loc[r].sum()) for r in ("West", "CEUS"))
axc.annotate(f"West\n{n_west} events", xy=(-1.45e6, 1.05e6), xytext=(-1.95e6, 0.42e6), size=BODY_PT, weight="bold",
             ha="center", va="center", color=TXT, linespacing=1.05, path_effects=HALO,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=SUB))
axc.text(0.55e6, 2.45e6, f"CEUS\n{n_ceus} events", size=BODY_PT, weight="bold", ha="center", va="center", color=TXT,
         linespacing=1.05, path_effects=HALO)
for key, txt, (dx, dy) in (("Mineral", "Mineral 2011\n(deferred)", (330e3, -330e3)),
                           ("Pawnee", "Pawnee 2016", (-260e3, 450e3))):
    p = pts[pts.place.str.contains(key, na=False)].iloc[0].geometry
    axc.annotate(txt, xy=(p.x, p.y), xytext=(p.x + dx, p.y + dy), size=SMALL_PT, ha="center", va="center", color=TXT,
                 linespacing=1.05, arrowprops=dict(arrowstyle="-", lw=0.5, color=SUB), zorder=6)
scalebar(axc, 0.02, 0.88, 500)
lg = ax_mm(92, 111, 86, 5); lg.axis("off")
from matplotlib.lines import Line2D                                           # noqa: E402
ms = np.sqrt(size(5.5))
hd = [Line2D([], [], ls="none", marker="o", ms=ms, mfc="none", mec="#333333", mew=0.5, label="calibration only (2000–2006)"),
      Line2D([], [], ls="none", marker="o", ms=ms, mfc="#333333", mec="white", mew=0.3, label="scored (2007–2024)"),
      Line2D([], [], ls="none", marker="X", ms=ms * 1.25, mfc="none", mec="#B3261E", mew=0.9, label="deferred")]
lg.legend(handles=hd, ncol=3, loc="center", frameon=False, fontsize=SMALL_PT, handletextpad=0.3, columnspacing=1.6,
          borderaxespad=0)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "figS_regions.pdf")
fig.savefig(OUT / "figS_regions.png", dpi=600)
print("saved", OUT / "figS_regions.pdf", "|", TABLE)
