"""Figure 1 component (REAL): the Pecos River system with the 11 study gauges in it, and one gauge's flow history, to be assembled by hand
to assemble by hand.
Map, conceptual but true to geography: the Pecos main stem smoothed (sd 7 km) and tapered downstream, for each tributary gauge its trunk
(the longest flow path upstream, smoothed) and one smoothed stroke to its confluence, the gauges' catchments as soft blobs inside the whole Pecos basin above Orla, TX (pale) (USGS NLDI / NHDPlus, data/MANIFEST D003c); gauges at the
catchment outlets (Black River above Malaga filled); towns as grey squares at their standard coordinates (context only).
Callout: one line from the Black River gauge to its daily flow, Oct 1997 to evening t = 11 Sep 2013 (Caravan streamflow,
local data root), drawn vertically: time runs down, flow (log) to the right; 30-day running maximum, Gaussian-smoothed.
Type (2026-11-25): drawn at the scale of the Affinity canvas of Figure 1 (423 mm wide, printed at 180 mm, factor 0.4255), every
label 15.5 pt there = 6.6 pt in print (house floor 6.5 pt), Aptos; labels that would collide get a thin leader line.
Contract: claim = the forecast gauge is one of many sampled along a real river, each with its own flood history; palette =
neutral (land, towns, text) + signal blue (water, flow) + accent red (flood). Transparent background; SVG/PDF keep text
editable. Output: components/c1_pecos_basin{,_nolabels}.{svg,pdf,tiff,png}. Run with PYTHONPATH=../../src; an argument sets another
output folder."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects
from matplotlib.patches import Polygon
from paperfigs.figstyle import register_aptos

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
RIV = DATA / "rivers" / "pecos"
CRS = "ESRI:102008"
SEL = "08405500"                                                     # Black River above Malaga, NM
T0, T = pd.Timestamp("1997-10-01"), pd.Timestamp("2013-09-11")
Q2 = float(pd.read_csv(HERE.parent / "EXP-003-flood-lstm" / "fig_extract_example.csv").q2.iloc[0])   # observed 2-year flow

INK, MUTED, TOWN = "#1A1A1A", "#6B6B6B", "#5B4A3B"                                    # neutral family
LAND, LAND_EDGE, LAND_SEL, LAND_SEL_EDGE = "#E4EBDC", "#C3CDB8", "#D2E3C4", "#7E9A68"
BASIN, BASIN_EDGE = "#F4F5F1", "#B9C2AE"                 # the whole Pecos basin above Orla, TX
WATER, FLOW, FLOW_FILL = "#4F8FC9", "#2B5F9E", "#C9DAEE"              # signal family
FLOOD = "#B2282B"                                                    # accent
GAUGES = ["08377900", "08378500", "08379500", "08380500", "08390500", "08398500", "08401200", "08401900", "08405150", "08405500",
          "08408500"]
LAB = {"08377900": "Rio Mora", "08378500": "Pecos nr Pecos", "08379500": "Pecos nr Anton Chico", "08380500": "Gallinas Creek",
       "08390500": "Rio Hondo", "08398500": "Rio Penasco", "08401200": "S. Seven Rivers", "08401900": "Rocky Arroyo",
       "08405150": "Dark Canyon", "08405500": "Black River", "08408500": "Delaware River"}
OFF = {"08377900": (-2.6, 3.2), "08378500": (-2.6, -1.6), "08379500": (-2.8, -1.6), "08380500": (2.8, 1.6),
       "08390500": (-2.8, -0.4), "08398500": (-7.0, 5.5), "08401200": (-10.0, 3.9), "08401900": (-14.0, 2.2),
       "08405150": (-18.0, 0.2), "08405500": (-16.0, -2.4), "08408500": (-8.0, -7.5)}                  # mm; leader if |dx| > 5
TOWNS = [("Las Vegas", -105.22, 35.59, "left"), ("Santa Rosa", -104.68, 34.94, "right"), ("Fort Sumner", -104.24, 34.47, "right"),
         ("Roswell", -104.52, 33.39, "above"), ("Artesia", -104.40, 32.84, "right"), ("Carlsbad", -104.23, 32.42, "left")]

FS, LW = 15.5, 1.27                                                  # label size (pt) and line scale on the canvas
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": [register_aptos(), "DejaVu Sans"], "font.size": FS,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "legend.frameon": False})


def rd(f):
    g = gpd.read_file(RIV / f).to_crs(CRS)
    g["geometry"] = g.geometry.simplify(150)                         # 150 m: invisible at print size, smaller files
    return g


main = rd("mainstem_08412500.geojson")
cats = {s: rd(f"basin_{s}.geojson") for s in GAUGES}
ups = {s: rd(f"upstream_{s}.geojson") for s in GAUGES}
downs = {s: rd(f"downstream_{s}.geojson") for s in GAUGES}
bas = pd.read_csv(DATA / "basins.csv", usecols=["gauge_id", "gauge_lat", "gauge_lon"])
bas["sid"] = bas.gauge_id.str.split("_").str[1]
bas = bas[bas.sid.isin(GAUGES)]
pts = gpd.GeoDataFrame(bas, geometry=gpd.points_from_xy(bas.gauge_lon, bas.gauge_lat), crs=4326).to_crs(CRS)
towns = gpd.GeoDataFrame(pd.DataFrame(TOWNS, columns=["name", "lon", "lat", "side"]),
                         geometry=gpd.points_from_xy([t[1] for t in TOWNS], [t[2] for t in TOWNS]), crs=4326).to_crs(CRS)
PB = gpd.read_file(RIV / "basin_08412500.geojson").to_crs(CRS).geometry.union_all().simplify(1500)
PB = PB.buffer(6e3, quad_segs=24).buffer(-6e3, quad_segs=24)        # soft outline of the whole basin
from shapely.geometry import Polygon as SPolygon, MultiPolygon
PB = MultiPolygon([SPolygon(g.exterior) for g in getattr(PB, 'geoms', [PB])]) if PB.geom_type == 'MultiPolygon' else SPolygon(PB.exterior)   # no holes
b = np.array([c.total_bounds for c in cats.values()] + [PB.bounds])  # frame: the basin and all catchments, with a margin
x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
XL, YL = (x0 - 60e3, x1 + 12e3), (y0 - 8e3, y1 + 8e3)
H = 205.0                                                            # component height (mm)
WM = H * (XL[1] - XL[0]) / (YL[1] - YL[0])                           # map width at true aspect
MPM = (XL[1] - XL[0]) / WM                                           # metres per mm on the map
WC = 56.0                                                            # width of the flow-history part (mm)
PATH_X0, YB, RB, THETA, L2, BW = WM + 12.0, 131.5, 25.3, np.radians(35), 34.2, 44.3   # ribbon: x, fold height, radius, turn, run, width
WF = WM + WC

# ---- conceptual river: smoothed, tapered main stem; one smooth stroke per tributary gauge; soft catchment blobs ----
from shapely.ops import linemerge, unary_union
from shapely.geometry import Point, LineString
from scipy.ndimage import gaussian_filter1d
from matplotlib.collections import LineCollection


def ordered(geoms, start):
    """Merge line parts and orient the result so that it starts nearest to `start`."""
    m = linemerge(unary_union(list(geoms)))
    if m.geom_type == "MultiLineString":
        m = max(m.geoms, key=lambda l: l.length)
    c = np.asarray(m.coords)[:, :2]
    return c if np.hypot(*(c[0] - start)) <= np.hypot(*(c[-1] - start)) else c[::-1]


def resample(c, step=500.0):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    sn = np.arange(0, s[-1], step)
    return np.c_[np.interp(sn, s, c[:, 0]), np.interp(sn, s, c[:, 1])]


def smooth(c, sd_m, step=500.0):
    k = sd_m / step
    return np.c_[gaussian_filter1d(c[:, 0], k, mode="nearest"), gaussian_filter1d(c[:, 1], k, mode="nearest")]


top = np.array([b[:, 0].mean(), y1 + 1e6])
MS = smooth(resample(ordered(main.geometry, top)), 7e3)              # main stem, north to south, smoothed (sd 7 km)
MS_line = LineString(MS)
raw_main = unary_union(list(main.geometry))
ON_MAIN = {"08378500", "08379500"}                                   # gauges on the Pecos itself
GPOS, TRIB = {}, {}
for _, r in pts.iterrows():
    gp = np.array([r.geometry.x, r.geometry.y])
    if r.sid in ON_MAIN:
        sp = MS_line.interpolate(MS_line.project(Point(gp)))
        GPOS[r.sid] = np.array([sp.x, sp.y]); continue
    c = resample(ordered(downs[r.sid].geometry, gp))
    d = np.array([raw_main.distance(Point(x)) for x in c])
    k = int(np.argmax(d < 1500)) if (d < 1500).any() else len(c) - 1
    c = c[: max(k, 3) + 1]
    end = MS_line.interpolate(MS_line.project(Point(c[-1])))
    c[-1] = [end.x, end.y]
    cs = smooth(c, 3e3); cs[0], cs[-1] = c[0], c[-1]                   # keep the gauge and the confluence fixed
    TRIB[r.sid] = cs; GPOS[r.sid] = c[0]
# tributary trunks: the longest flow path upstream of each gauge through its NHDPlus network (flowlines are digitised
# downstream; nodes are the shared segment ends), smoothed like the main stem
import networkx as nx


def trunk(s, gp):
    g = gpd.read_file(RIV / f"upstream_{s}.geojson").to_crs(CRS)
    G = nx.DiGraph()
    for l in g.geometry:
        c = np.asarray(l.coords)[:, :2]
        a_, b_ = tuple(np.round(c[0])), tuple(np.round(c[-1]))
        G.add_edge(a_, b_, w=float(np.hypot(*np.diff(c, axis=0).T).sum()), xy=c)
    out_ = min((n for n in G if G.out_degree(n) == 0), key=lambda n: np.hypot(n[0] - gp[0], n[1] - gp[1]))
    sub = G.subgraph(nx.ancestors(G, out_) | {out_})
    path = nx.dag_longest_path(sub, weight="w")
    c = np.vstack([G.edges[u, v]["xy"] for u, v in zip(path[:-1], path[1:])])
    return smooth(resample(c), 2e3)                                   # source -> gauge


TRUNK = {s: trunk(s, GPOS[s]) for s in GAUGES if s not in ON_MAIN}
BLOB = {s: cats[s].geometry.iloc[0].simplify(800).buffer(5e3, quad_segs=24).buffer(-5e3, quad_segs=24)
        for s in GAUGES}                                             # soft catchments: rounded, same extent

q = pd.read_parquet(DATA / "pred.parquet", filters=[("gauge_id", "==", f"hysets_{SEL}")])
q = q[(q.date >= T0) & (q.date <= T)].sort_values("date")
qs = q.set_index("date").q_obs.clip(lower=0.01)
env = 10 ** np.log10(qs.rolling(31, center=True, min_periods=1).max()).rolling(61, center=True, min_periods=1,
                                                                               win_type="gaussian").mean(std=10)
fl = q[q.q_obs > Q2]

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "components"; out.mkdir(exist_ok=True)
for labels in (True, False):
    fig = plt.figure(figsize=(WF / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, WM / WF, 1])
    gpd.GeoSeries([PB]).plot(ax=ax, color=BASIN, edgecolor=BASIN_EDGE, linewidth=0.6, zorder=0.5)
    for s in GAUGES:
        gpd.GeoSeries([BLOB[s]]).plot(ax=ax, color=LAND_SEL if s == SEL else LAND, edgecolor=LAND_SEL_EDGE if s == SEL else "white",
                                      linewidth=0.8, zorder=1.5 if s == SEL else 1)
    for s, c in TRUNK.items():                                       # tributary trunk inside the catchment, tapering to the source
        sg_ = np.stack([c[:-1], c[1:]], axis=1)
        ax.add_collection(LineCollection(sg_, linewidths=np.linspace(0.4, 1.3, len(sg_)), colors=WATER, capstyle="round", zorder=2))
    for s, c in TRIB.items():
        ax.plot(c[:, 0], c[:, 1], color=WATER, lw=1.3, solid_capstyle="round", zorder=2)
    seg = np.stack([MS[:-1], MS[1:]], axis=1)                        # tapered main stem: thin at the source, wide downstream
    ax.add_collection(LineCollection(seg, linewidths=np.linspace(1.0, 4.2, len(seg)), colors=WATER, capstyle="round", zorder=3))
    ax.scatter(towns.geometry.x, towns.geometry.y, s=34, marker="s", color=TOWN, edgecolor="white", linewidth=0.4,
               zorder=5)                                             # squares = towns; circles = gauges
    for _, r in pts.iterrows():
        sel = r.sid == SEL
        ax.plot(*GPOS[r.sid], marker="o", ms=8.6 if sel else 5.6, mfc=INK if sel else "white", mec=INK,
                mew=1.1, zorder=6)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.axis("off")
    if labels:
        for _, r in pts.iterrows():
            dx, dy = OFF[r.sid]
            gx, gy = GPOS[r.sid]
            lx, ly = gx + dx * MPM, gy + dy * MPM
            if abs(dx) > 5:
                ax.plot([lx + 0.8 * MPM, gx], [ly, gy], color=MUTED, lw=0.7, zorder=5.5)
            ax.text(lx, ly, LAB[r.sid], fontsize=FS, ha="right" if dx < 0 else "left", va="center", color=INK,
                    fontweight="bold" if r.sid == SEL else None, zorder=9,
                    path_effects=[mpl.patheffects.withStroke(linewidth=3.0, foreground="white")])        # halo over rivers
        TOFF = {"Las Vegas": (2.4, -1.8, "left"), "Santa Rosa": (-2.6, 0, "right"), "Fort Sumner": (-2.6, 0, "right"),
                "Roswell": (-4.5, 5.0, "center"), "Artesia": (3.4, 3.0, "left"), "Carlsbad": (3.6, 1.4, "left")}
        for _, r in towns.iterrows():
            dx, dy, ha = TOFF[r["name"]]
            ax.text(r.geometry.x + dx * MPM, r.geometry.y + dy * MPM, r["name"], ha=ha, va="center", fontsize=FS, color=TOWN,
                    fontstyle="italic", zorder=9, path_effects=[mpl.patheffects.withStroke(linewidth=2.4, foreground=BASIN)])
        mx, my = main.geometry.iloc[int(len(main) * 0.55)].coords[0]
        ax.text(mx + 3.0 * MPM, my + 4 * MPM, "Pecos\nRiver", fontsize=FS, color=FLOW, fontstyle="italic", ha="left", va="center",
                linespacing=1.0)

    # scale bar, lower left: alternating 0-50-100 km segments with ticks (drawn in both versions; numbers only with labels)
    sx, sy, bh = XL[0] + 2.0 * MPM, YL[0] + 5.0 * MPM, 1.4 * MPM
    for k_, (a_, b_) in enumerate(((0, 25e3), (25e3, 50e3))):
        ax.add_patch(mpl.patches.Rectangle((sx + a_, sy), b_ - a_, bh, fc=INK if k_ != 1 else "white", ec=INK, lw=0.7, zorder=8))
    if labels:
        for v, lab_ in ((0, "0"), (50, "50 km")):
            ax.text(sx + v * 1e3, sy + bh + 1.0 * MPM, lab_, fontsize=FS, ha="left" if v == 0 else "center", va="bottom", color=INK)

    # ---- the flow history of the selected gauge as a ribbon: straight up from t, then folding to the left ----
    # The time axis is a path in mm on the canvas: from t (bottom, level with the gauge) straight up, then an arc turning
    # left and a straight run towards the upper left; flow (log) extends to the right of the direction of travel.
    ov = fig.add_axes([0, 0, 1, 1], zorder=3); ov.set_xlim(0, WF); ov.set_ylim(0, H); ov.set_aspect("equal"); ov.axis("off")
    ov.patch.set_alpha(0)
    g = pts[pts.sid == SEL].geometry.iloc[0]
    GX, GY = (g.x - XL[0]) / MPM, (g.y - YL[0]) / MPM                  # the gauge on the canvas (mm)
    X0, YT = PATH_X0, GY - 2.0                                       # baseline at t
    pth = [np.c_[np.full(200, X0), np.linspace(YT, YB, 200)]]        # straight part
    a = np.linspace(0, THETA, 120)
    pth.append(np.c_[X0 - RB + RB * np.cos(a), YB + RB * np.sin(a)])  # the fold: an arc turning left
    d = np.array([-np.sin(THETA), np.cos(THETA)])
    e = pth[-1][-1]
    pth.append(e + np.outer(np.linspace(0, L2, 200), d))             # straight run to the upper left
    Pth = np.vstack(pth)
    sl = np.r_[0, np.cumsum(np.hypot(*np.diff(Pth, axis=0).T))]; S = sl[-1]
    tg = np.gradient(Pth, axis=0); tg /= np.hypot(tg[:, 0], tg[:, 1])[:, None]
    nrm = np.c_[tg[:, 1], -tg[:, 0]]                                 # right of the direction of travel
    LO, HI = np.log10(0.01), np.log10(5.0)
    hh = lambda v: (np.log10(np.clip(v, 0.01, 5.0)) - LO) / (HI - LO) * BW
    ss = lambda dates: S * ((T - pd.DatetimeIndex(dates)) / (T - T0)).to_numpy(dtype=float)
    def at(s, h):
        s = np.atleast_1d(s); h = np.broadcast_to(h, s.shape)
        bx = np.interp(s, sl, Pth[:, 0]); by = np.interp(s, sl, Pth[:, 1])
        nx = np.interp(s, sl, nrm[:, 0]); ny = np.interp(s, sl, nrm[:, 1]); n = np.hypot(nx, ny)
        return bx + h * nx / n, by + h * ny / n
    se = ss(env.index); he = hh(env.to_numpy())
    cx_, cy_ = at(se, he)
    bx_, by_ = at(se[::-1], 0.0)
    ov.add_patch(Polygon(np.r_[np.c_[cx_, cy_], np.c_[bx_, by_]], closed=True, fc=FLOW_FILL, ec="none", zorder=1))
    ov.plot(cx_, cy_, color=FLOW, lw=1.3, zorder=2)
    sg = np.linspace(0, S, 400)
    ov.plot(*at(sg, 0.0), color=INK, lw=0.6, zorder=3)               # the time axis
    ov.plot(*at(sg, hh(Q2)), color=FLOOD, lw=1.1, zorder=3)          # flood level, parallel to the axis
    fx, fy = at(ss(fl.date), hh(fl.q_obs.to_numpy()))
    ov.scatter(fx, fy, s=16, color=FLOOD, lw=0, zorder=4)
    for yr in (1998, 2001, 2004, 2007, 2010, 2013):                  # year ticks on the left of the axis
        s_ = ss([pd.Timestamp(f"{yr}-01-01")])[0]
        ov.plot(*at([s_, s_], np.array([0.0, -1.5])), color=INK, lw=0.8, zorder=3)
        if labels:
            lx, ly = at(s_, -2.4)
            ov.text(lx[0], ly[0], str(yr), fontsize=FS, ha="right", va="center", color=INK)
    ov.plot(*at([0, 0], np.array([0.0, BW])), color=INK, lw=0.8, zorder=4)          # t, across the ribbon
    for v in (0.01, 0.1, 1):                                         # flow ticks along the t line
        tx, ty = at(0.0, hh(v))
        ov.plot([tx[0], tx[0]], [ty[0], ty[0] - 1.5], color=INK, lw=0.8, zorder=4)
        if labels:
            ov.text(tx[0], ty[0] - 2.0, f"{v:g}", fontsize=FS, ha="center", va="top", color=INK)
    ov.plot([GX, X0], [GY, YT], color=INK, lw=0.6, zorder=5)         # the callout: one line from the gauge to t
    if labels:
        tx, ty = at(0.0, BW / 2)
        ov.text(tx[0], ty[0] - 8.6, "flow (mm/day)", fontsize=FS, ha="center", va="top", color=INK)
        ov.text(X0 + 1.0, YT + 0.6, "t", fontsize=FS, fontweight="bold", ha="left", va="bottom", color=INK)
        fx2, fy2 = at(ss([pd.Timestamp("2011-06-01")])[0], hh(Q2) + 1.2)
        ov.text(fx2[0], fy2[0], "flood\nlevel", fontsize=FS, color=FLOOD, ha="left", va="center", linespacing=1.0)
    name = "c1_pecos_basin" if labels else "c1_pecos_basin_nolabels"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)
print(f"{WF:.1f} x {H:.1f} mm")
