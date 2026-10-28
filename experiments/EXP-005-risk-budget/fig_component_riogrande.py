"""Figure 1 component (REAL), Rio Grande version: the Rio Grande and its tributary the Pecos with the 21 study gauges of the
Rio Grande region, and one gauge's flow history, for Xiayin to assemble by hand.
Map, conceptual but true to geography: Rio Grande and Pecos main stems smoothed (sd 8 km) and tapered downstream, one smoothed
stroke per gauge from its outlet to its confluence (Tularosa Creek ends in a closed basin), catchments as soft blobs (USGS
NLDI / NHDPlus, data/MANIFEST D003c, D003d; the lower Pecos is cut at its Rio Grande confluence); gauges as circles (Black River above Malaga filled), cities as squares at their
standard coordinates (context only). Callout: one line from the Black River gauge to its daily flow, Oct 1997 to evening
t = 11 Sep 2013 (Caravan streamflow, local data root), as a ribbon running up from t and folding to the left.
Type follows the AAG graphics guidelines (text > 6 pt at final size, Arial, lines >= 0.3 pt); here 7.5-9.5 pt.
Output: components/c1_riogrande{,_nolabels}.{svg,pdf,tiff,png}. Run with PYTHONPATH=../../src."""
import os
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import LineCollection
from shapely.ops import linemerge, unary_union
from shapely.geometry import Point, LineString
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset")) / "caravan"
RP, RR = DATA / "rivers" / "pecos", DATA / "rivers" / "riogrande"
CRS = "ESRI:102008"
SEL = "08405500"                                                     # Black River above Malaga, NM
T0, T = pd.Timestamp("1997-10-01"), pd.Timestamp("2013-09-11")
Q2 = float(pd.read_csv(HERE.parent / "EXP-003-flood-lstm" / "fig_extract_example.csv").q2.iloc[0])   # observed 2-year flow

INK, MUTED, TOWN = "#1A1A1A", "#6B6B6B", "#5B4A3B"
LAND, LAND_SEL, LAND_SEL_EDGE = "#EEF1EA", "#D7E6CB", "#7E9A68"
WATER, FLOW, FLOW_FILL, FLOOD = "#4F8FC9", "#2B5F9E", "#C9DAEE", "#B2282B"
PECOS = ["08377900", "08378500", "08379500", "08380500", "08390500", "08398500", "08401200", "08401900", "08405150", "08405500",
         "08408500"]
OTHER = ["08481500", "08334000", "08324000", "08291000", "08279000", "08289000", "08269000", "08267500", "08284100", "08247500"]
GAUGES = PECOS + OTHER
TOWNS = [("Albuquerque", -106.65, 35.08, "left"), ("Las Cruces", -106.76, 32.32, "left"),
         ("El Paso", -106.49, 31.76, "right"), ("Roswell", -104.52, 33.39, "right"), ("Carlsbad", -104.23, 32.42, "right"),
         ("Alamosa", -105.87, 37.47, "left")]

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6, "legend.frameon": False})


def rd(path):
    g = gpd.read_file(path).to_crs(CRS)
    g["geometry"] = g.geometry.simplify(300)
    return g


folder = lambda s: RP if s in PECOS else RR
cats = {s: rd(folder(s) / f"basin_{s}.geojson") for s in GAUGES}
downs = {s: rd(folder(s) / f"downstream_{s}.geojson") for s in GAUGES}
rg = rd(RR / "mainstem_rg_08450900.geojson")
pecos = pd.concat([rd(RP / "mainstem_08412500.geojson"), rd(RR / "pecos_lower_08412500.geojson")])     # lower file runs past the confluence
bas = pd.read_csv(DATA / "basins.csv", usecols=["gauge_id", "gauge_lat", "gauge_lon"])
bas["sid"] = bas.gauge_id.str.split("_").str[1]
bas = bas[bas.sid.isin(GAUGES)]
pts = gpd.GeoDataFrame(bas, geometry=gpd.points_from_xy(bas.gauge_lon, bas.gauge_lat), crs=4326).to_crs(CRS)
towns = gpd.GeoDataFrame(pd.DataFrame(TOWNS, columns=["name", "lon", "lat", "side"]),
                         geometry=gpd.points_from_xy([t[1] for t in TOWNS], [t[2] for t in TOWNS]), crs=4326).to_crs(CRS)


def ordered(geoms, start):
    m = linemerge(unary_union(list(geoms)))
    if m.geom_type == "MultiLineString":
        m = max(m.geoms, key=lambda l: l.length)
    c = np.asarray(m.coords)[:, :2]
    return c if np.hypot(*(c[0] - start)) <= np.hypot(*(c[-1] - start)) else c[::-1]


def resample(c, step=1000.0):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    sn = np.arange(0, s[-1], step)
    return np.c_[np.interp(sn, s, c[:, 0]), np.interp(sn, s, c[:, 1])]


def smooth(c, sd_m, step=1000.0):
    k = sd_m / step
    return np.c_[gaussian_filter1d(c[:, 0], k, mode="nearest"), gaussian_filter1d(c[:, 1], k, mode="nearest")]


NORTH = np.array([0.0, 1e8])
RG = smooth(resample(ordered(rg.geometry, NORTH)), 8e3)              # north (source) to south
_pc = resample(ordered(pecos.geometry, NORTH))
_rgraw = unary_union(list(rg.geometry))
_d = np.array([_rgraw.distance(Point(x)) for x in _pc])
_pc = _pc[: int(np.argmax(_d < 1500)) + 1] if (_d < 1500).any() else _pc       # stop the Pecos at its Rio Grande confluence
PC = smooth(_pc, 8e3); PC[-1] = _pc[-1]
MAINS = {"rg": (rg, RG, LineString(RG)), "pc": (pecos, PC, LineString(PC))}
raw = {k: unary_union(list(v[0].geometry)) for k, v in MAINS.items()}
ON_MAIN = {"08378500", "08379500"}                                   # gauges on the Pecos itself
GPOS, TRIB = {}, {}
for _, r in pts.iterrows():
    gp = np.array([r.geometry.x, r.geometry.y])
    if r.sid in ON_MAIN:
        sp = MAINS["pc"][2].interpolate(MAINS["pc"][2].project(Point(gp))); GPOS[r.sid] = np.array([sp.x, sp.y]); continue
    c = resample(ordered(downs[r.sid].geometry, gp))
    dist = {k: np.array([raw[k].distance(Point(x)) for x in c]) for k in raw}
    hit = {k: int(np.argmax(d < 1500)) for k, d in dist.items() if (d < 1500).any()}
    if hit:
        k = min(hit, key=hit.get); c = c[: max(hit[k], 3) + 1]
        end = MAINS[k][2].interpolate(MAINS[k][2].project(Point(c[-1]))); c[-1] = [end.x, end.y]
    elif s_ := min(MAINS, key=lambda k: MAINS[k][2].distance(Point(c[-1]))):
        if MAINS[s_][2].distance(Point(c[-1])) < 25e3 and r.sid != "08481500":   # downstream file ends short of the main stem
            end = MAINS[s_][2].interpolate(MAINS[s_][2].project(Point(c[-1]))); c = np.r_[c, [[end.x, end.y]]]
    cs = smooth(c, 3e3); cs[0], cs[-1] = c[0], c[-1]
    TRIB[r.sid] = cs; GPOS[r.sid] = c[0]
BLOB = {s: cats[s].geometry.iloc[0].simplify(800).buffer(5e3, quad_segs=24).buffer(-5e3, quad_segs=24) for s in GAUGES}

allb = np.array([g.total_bounds for g in cats.values()] + [np.r_[RG.min(0), RG.max(0)], np.r_[PC.min(0), PC.max(0)]])
x0, y0, x1, y1 = allb[:, 0].min(), allb[:, 1].min(), allb[:, 2].max(), allb[:, 3].max()
XL, YL = (x0 - 30e3, x1 + 15e3), (y0 - 15e3, y1 + 15e3)
WM = 78.0
H = WM * (YL[1] - YL[0]) / (XL[1] - XL[0])
MPM = (XL[1] - XL[0]) / WM
WC = 46.0
WF = WM + WC
PATH_X0, YB, RB, THETA, L2, BW = WM + 6.0, 0.70 * H, 16.0, np.radians(30), 0.16 * H, 32.0

q = pd.read_parquet(DATA / "pred.parquet", filters=[("gauge_id", "==", f"hysets_{SEL}")])
q = q[(q.date >= T0) & (q.date <= T)].sort_values("date")
qs = q.set_index("date").q_obs.clip(lower=0.01)
env = 10 ** np.log10(qs.rolling(31, center=True, min_periods=1).max()).rolling(61, center=True, min_periods=1,
                                                                               win_type="gaussian").mean(std=10)
fl = q[q.q_obs > Q2]


def taper(ax, C, w0, w1):
    seg = np.stack([C[:-1], C[1:]], axis=1)
    ax.add_collection(LineCollection(seg, linewidths=np.linspace(w0, w1, len(seg)), colors=WATER, capstyle="round", zorder=3))


out = HERE / "components"; out.mkdir(exist_ok=True)
for labels in (True, False):
    fig = plt.figure(figsize=(WF / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, WM / WF, 1])
    for s in GAUGES:
        gpd.GeoSeries([BLOB[s]]).plot(ax=ax, color=LAND_SEL if s == SEL else LAND, edgecolor=LAND_SEL_EDGE if s == SEL else "white",
                                      linewidth=0.7, zorder=1.5 if s == SEL else 1)
    for s, c in TRIB.items():
        ax.plot(c[:, 0], c[:, 1], color=WATER, lw=0.8, solid_capstyle="round", zorder=2)
    taper(ax, RG, 0.9, 3.2); taper(ax, PC, 0.7, 2.2)
    ax.scatter(towns.geometry.x, towns.geometry.y, s=12, marker="s", color=TOWN, edgecolor="white", linewidth=0.4, zorder=5)
    for s in GAUGES:
        sel = s == SEL
        ax.plot(*GPOS[s], marker="o", ms=4.6 if sel else 3.0, mfc=INK if sel else "white", mec=INK, mew=0.7, zorder=6)
    ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal"); ax.axis("off")
    if labels:
        ax.annotate("Black River", tuple(GPOS[SEL]), xytext=(-6, -4), textcoords="offset points", fontsize=8.0, fontweight="bold",
                    ha="right", va="center", color=INK, zorder=9)
        for _, r in towns.iterrows():
            ax.text(r.geometry.x + (1.5 if r.side == "left" else -1.5) * MPM, r.geometry.y, r["name"], fontsize=7.5, color=TOWN,
                    fontstyle="italic", ha=r.side, va="center", zorder=9)
        for C, name, f in ((RG, "Rio\nGrande", 0.70), (PC, "Pecos\nRiver", 0.45)):
            mx, my = C[int(len(C) * f)]
            ax.text(mx + 2.5 * MPM, my, name, fontsize=9.5, color=FLOW, fontstyle="italic", ha="left", va="center", linespacing=1.0)
        sx, sy = XL[0] + 3e3, YL[0] + 0.08 * (YL[1] - YL[0])                                   # 100 km scale bar
        ax.plot([sx, sx + 100e3], [sy, sy], color=INK, lw=0.8, solid_capstyle="butt")
        ax.text(sx + 50e3, sy + 1.0 * MPM, "100 km", fontsize=8.0, ha="center", va="bottom", color=INK)
        ax.text(sx, sy + 6.0 * MPM, f"Rio Grande region:\n{len(GAUGES)} gauges (circles)", fontsize=8.0, color=INK,
                ha="left", va="bottom", linespacing=1.1)
    # ---- the flow history of the selected gauge as a ribbon: straight up from t, then folding to the left ----
    # The time axis is a path in mm on the canvas: from t (bottom, level with the gauge) straight up, then an arc turning
    # left and a straight run towards the upper left; flow (log) extends to the right of the direction of travel.
    ov = fig.add_axes([0, 0, 1, 1], zorder=3); ov.set_xlim(0, WF); ov.set_ylim(0, H); ov.set_aspect("equal"); ov.axis("off")
    ov.patch.set_alpha(0)
    GX, GY = (GPOS[SEL][0] - XL[0]) / MPM, (GPOS[SEL][1] - YL[0]) / MPM                  # the gauge on the canvas (mm)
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
    ov.plot(cx_, cy_, color=FLOW, lw=0.9, zorder=2)
    sg = np.linspace(0, S, 400)
    ov.plot(*at(sg, 0.0), color=INK, lw=0.6, zorder=3)               # the time axis
    ov.plot(*at(sg, hh(Q2)), color=FLOOD, lw=0.7, zorder=3)          # flood level, parallel to the axis
    fx, fy = at(ss(fl.date), hh(fl.q_obs.to_numpy()))
    ov.scatter(fx, fy, s=6, color=FLOOD, lw=0, zorder=4)
    for yr in (1998, 2001, 2004, 2007, 2010, 2013):                  # year ticks on the left of the axis
        s_ = ss([pd.Timestamp(f"{yr}-01-01")])[0]
        ov.plot(*at([s_, s_], np.array([0.0, -1.2])), color=INK, lw=0.6, zorder=3)
        if labels:
            lx, ly = at(s_, -2.0)
            ov.text(lx[0], ly[0], str(yr), fontsize=8.0, ha="right", va="center", color=INK)
    ov.plot(*at([0, 0], np.array([0.0, BW])), color=INK, lw=0.8, zorder=4)          # t, across the ribbon
    for v in (0.01, 0.1, 1):                                         # flow ticks along the t line
        tx, ty = at(0.0, hh(v))
        ov.plot([tx[0], tx[0]], [ty[0], ty[0] - 1.2], color=INK, lw=0.6, zorder=4)
        if labels:
            ov.text(tx[0], ty[0] - 1.8, f"{v:g}", fontsize=8.0, ha="center", va="top", color=INK)
    ov.plot([GX, X0], [GY, YT], color=INK, lw=0.6, zorder=5)         # the callout: one line from the gauge to t
    if labels:
        tx, ty = at(0.0, BW / 2)
        ov.text(tx[0], ty[0] - 5.0, "flow (mm/day)", fontsize=8.5, ha="center", va="top", color=INK)
        ov.text(X0 + 0.8, YT + 1.0, "t", fontsize=8.5, fontweight="bold", ha="left", va="bottom", color=INK)
        fx2, fy2 = at(ss([pd.Timestamp("2011-06-01")])[0], hh(Q2) + 0.8)
        ov.text(fx2[0], fy2[0], "flood\nlevel", fontsize=7.5, color=FLOOD, ha="left", va="center", linespacing=1.0)
        ov.text(WF - 1.0, H - 1.5, "Black River above Malaga", fontsize=9.5, fontweight="bold", ha="right", va="top", color=INK)
        ov.text(WF - 1.0, H - 4.6, "flow, Oct 1997 to evening t", fontsize=8.0, ha="right", va="top", color=MUTED)
    name = "c1_riogrande" if labels else "c1_riogrande_nolabels"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)
print(f"{WF:.1f} x {H:.1f} mm")
