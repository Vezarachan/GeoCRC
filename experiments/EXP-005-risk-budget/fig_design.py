"""Experimental design figure: the three cases side by side, in the order of a decision (after the SCoRE panel Xiayin supplied)
and in the style of her Figure 1 (figures/concept.pdf). Each column, top to bottom:
  a new decision unit with an unknown outcome Y -> the GeoAI base model -> the risk to control (loss L) -> GeoCRC with the
  partition it calibrates in (REAL map: HydroBASINS level-3 regions, GACCs, NSHM West / CEUS; region shades only tell regions
  apart) -> two branches: defer (too little history in the region) or act, with the promise: expected risk <= alpha in every
  region (the per-region average over units, not a per-unit guarantee).
Facts from EXP-003 (flood), EXP-004 (wildfire), EXP-001 (earthquake). Type follows the AAG graphics guidelines.
Output: components/c11_design.{svg,pdf,tiff,png}. Run with PYTHONPATH=../../src."""
import os, sys, re
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from regimecrc.figstyle import head_font, head_dx, HEAD_PT
HDX = head_dx() * 25.4 / 72                                      # letter-to-title gap in mm
E1, E4 = HERE.parent / "EXP-001-earthquake-ipe", HERE.parent / "EXP-004-fpa-fod"
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset"))
INK, MUTED, FRAME, HOLD = "#1A1A1A", "#6B6B6B", "#9A9A9A", "#8A8A8A"
GEO, GEO_FILL, BAD = "#1F4E99", "#DCE6F4", "#B2282B"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
                     "mathtext.fontset": "dejavusans", "svg.fonttype": "none", "pdf.fonttype": 42})
W, H = 180.0, 156.0
GAP = 3.0; CW = (W - 2 * GAP) / 3

Y0 = 7.5                                                         # crop the empty strip below panels b-d
HF = H - Y0
fig = plt.figure(figsize=(W / 25.4, HF / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(Y0, H); ax.axis("off")


def rbox(x0, y0, w, h, r=2.5, **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw))


def vline(x, y0, y1, col=FRAME, lw=1.4, head=True):
    ax.plot([x, x], [y0, y1 + (1.6 if head else 0)], color=col, lw=lw, solid_capstyle="butt")
    if head:
        ax.add_patch(Polygon([(x - 1.2, y1 + 1.8), (x, y1), (x + 1.2, y1 + 1.8)], fc=col, ec="none"))


def svg_path(file):
    txt = Path(file).read_text(); verts, codes = [], []
    for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', txt):
        tok = re.findall(r"[MmLlHhVvCcSsQqZz]|-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
        i, cmd, cur, start, lastc = 0, None, np.zeros(2), np.zeros(2), None
        while i < len(tok):
            if re.match(r"[A-Za-z]", tok[i]):
                cmd = tok[i]; i += 1
                if cmd in "Zz":
                    verts.append(start.copy()); codes.append(MPath.CLOSEPOLY); cur = start.copy(); lastc = None; continue
            rel, c = cmd.islower(), cmd.upper()
            take = lambda k: np.array([float(t) for t in tok[i:i + k]])
            if c == "M":
                p = take(2) + (cur if rel else 0); i += 2; verts.append(p); codes.append(MPath.MOVETO); cur = start = p; lastc = None
                cmd = "l" if rel else "L"
            elif c == "L":
                p = take(2) + (cur if rel else 0); i += 2; verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c in "HV":
                v = float(tok[i]); i += 1; p = cur.copy(); k = 0 if c == "H" else 1; p[k] = v + (cur[k] if rel else 0)
                verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c == "C":
                a = take(6).reshape(3, 2) + (cur if rel else 0); i += 6; verts += list(a); codes += [MPath.CURVE4] * 3
                lastc = a[1]; cur = a[2]
            elif c == "S":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4
                c1 = 2 * cur - lastc if lastc is not None else cur.copy()
                verts += [c1, a[0], a[1]]; codes += [MPath.CURVE4] * 3; lastc = a[0]; cur = a[1]
            elif c == "Q":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4; verts += [a[0], a[1]]; codes += [MPath.CURVE3] * 2
                lastc = None; cur = a[1]
    v = np.array(verts) * [1, -1]; lo, hi = v.min(0), v.max(0)
    return MPath((v - lo) / (hi - lo)[1], codes), (hi - lo)[0] / (hi - lo)[1]


BRAIN = svg_path(HERE / "icons" / "brain.svg")


def brain(x, y, h):
    p, asp = BRAIN
    ax.add_patch(PathPatch(MPath(p.vertices * h + [x - asp * h / 2, y - h / 2], p.codes), fc=INK, ec="none", zorder=4))


# ---------------- hazard glyphs with a red question mark (unknown outcome) ----------------
def glyph_flood(x, y):
    xs = np.linspace(0, 9, 60)
    for k in range(3):
        ax.plot(x + xs, y + 2.2 - k * 2.2 + 0.6 * np.sin(xs * 1.6), color="#4F8FC9", lw=1.4, solid_capstyle="round")


def glyph_fire(x, y):
    """A flame: rounded base, pointed and slightly bent tip, with an inner flame."""
    def flame(cx, by, w, h, bend):
        r = w / 2; cyc = by + r
        a = np.linspace(np.pi, 2 * np.pi, 40)
        arc = np.c_[cx + r * np.cos(a), cyc + r * np.sin(a)]                       # bottom: left -> right
        s = np.linspace(0, 1, 40)
        up = np.c_[cx + r * (1 - s) ** 1.6 + bend * s ** 2, cyc + (by + h - cyc) * s]   # right side up to the tip
        dn = np.c_[cx - r * (1 - s[::-1]) ** 1.6 + bend * s[::-1] ** 2, cyc + (by + h - cyc) * s[::-1]]
        return np.r_[arc, up[1:], dn[1:]]
    ax.add_patch(Polygon(flame(x + 4.5, y - 3.6, 6.4, 8.4, 0.9), closed=True, fc="#E8A08A", ec=BAD, lw=1.0, joinstyle="round"))
    ax.add_patch(Polygon(flame(x + 4.6, y - 3.1, 3.2, 4.6, 0.4), closed=True, fc="#F6D2B8", ec="none"))


def glyph_quake(x, y):
    xs = np.linspace(0, 9, 90); amp = np.exp(-((xs - 4.5) / 1.6) ** 2) * 3.2 + 0.25
    ax.plot(x + xs, y + amp * np.sin(xs * 9), color=INK, lw=1.0)


def question(x, y):
    ax.text(x, y, "?", fontsize=12, fontweight="bold", color=BAD, ha="center", va="center")



# ---------------- model cartoons (black line drawings, about 10 mm) ----------------
def icon_lstm(x, y):
    for k in range(3):
        rbox(x + k * 3.6, y - 1.6, 2.8, 3.2, r=0.6, fc="white", ec=INK, lw=0.9)
        if k < 2:
            ax.plot([x + k * 3.6 + 2.8, x + (k + 1) * 3.6], [y, y], color=INK, lw=0.9)
        ax.plot([x + k * 3.6 + 1.4] * 2, [y - 3.2, y - 1.6], color=INK, lw=0.7)
    ax.plot([x + 8.6, x + 8.6], [y + 1.6, y + 3.2], color=INK, lw=0.7)


def icon_tree(x, y):
    nodes = [(x + 4.5, y + 2.6), (x + 2.0, y), (x + 7.0, y), (x + 0.8, y - 2.6), (x + 3.2, y - 2.6), (x + 8.2, y - 2.6)]
    for a_, b_ in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5)):
        ax.plot(*zip(nodes[a_], nodes[b_]), color=INK, lw=0.8)
    for k, (px, py) in enumerate(nodes):
        ax.add_patch(Circle((px, py), 0.75, fc=INK if k >= 3 else "white", ec=INK, lw=0.8, zorder=3))


def icon_ipe(x, y):
    ax.plot([x, x, x + 9], [y + 3.4, y - 3, y - 3], color=INK, lw=0.9)
    d = np.linspace(0.3, 8.5, 40)
    ax.plot(x + d, y - 2.6 + 5.6 * np.exp(-d / 2.4), color=INK, lw=1.1)
    ax.text(x + 9, y - 3.4, "R", fontsize=6.5, ha="right", va="top", color=INK)
    ax.text(x + 0.8, y + 3.6, "MMI", fontsize=6.5, ha="left", va="top", color=INK)


# ---------------- REAL partitions (shades only tell neighbouring regions apart) ----------------
def shades(gdf, palette):
    """Greedy colouring: neighbouring regions get different shades of one hue."""
    geoms = list(gdf.geometry); cols = []
    for i, g in enumerate(geoms):
        used = {cols[j] for j in range(i) if g.buffer(1000).intersects(geoms[j])}
        cols.append(next(k for k in range(len(palette)) if k not in used))
    return [palette[k] for k in cols]


def map_flood(a):
    h = pd.concat([gpd.read_file(DATA / "caravan" / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    bas = pd.read_csv(DATA / "caravan" / "basins.csv", usecols=["gauge_lat", "gauge_lon", "region"])
    h["region"] = h.HYBAS_ID.astype(str); bas["region"] = bas.region.astype(str)
    g = gpd.GeoSeries(gpd.points_from_xy(bas.gauge_lon, bas.gauge_lat), crs=4326).to_crs("ESRI:102008")
    from shapely.geometry import box as sbox
    gx0, gx1 = np.percentile(g.x, [1, 99]); gy0, gy1 = np.percentile(g.y, [1, 99]); pad = 150e3
    frame = sbox(gx0 - pad, gy0 - pad, gx1 + pad, gy1 + pad)   # crop to 98% of the gauges (a few far-north ones fall outside)
    st = h[h.region.isin(bas.region.unique())].to_crs("ESRI:102008").reset_index(drop=True)
    st["geometry"] = st.geometry.simplify(8000).intersection(frame)
    st.plot(ax=a, color=shades(st, ["#D6E4F2", "#B8D0E8", "#9DBBDD", "#E6EEF7", "#C7DAEE"]), edgecolor="white", linewidth=0.6)
    a.scatter(g.x, g.y, s=0.5, color="#2B5F9E", lw=0)
    a.set_xlim(gx0 - pad, gx1 + pad); a.set_ylim(gy0 - pad, gy1 + pad)
    return f"{len(bas):,} gauges"


def map_fire(a):
    sys.path.insert(0, str(E4 / "figure_redesign")); import fire_common as FC
    G = FC.gaccs().reset_index(drop=True)
    G.plot(ax=a, color=shades(G, ["#F6DCD6", "#EDBFB5", "#E2A496", "#FAECE8", "#F1CEC6"]), edgecolor="white", linewidth=0.7)
    f = pd.read_parquet(DATA / "fpa_fod" / "fod_features.parquet", columns=["FIRE_YEAR", "LATITUDE", "LONGITUDE", "large100"])
    f = f[(f.FIRE_YEAR >= 2015) & (f.large100 == 1)]
    n_all = len(f)                                   # all scored large fires (= units.csv n_large, 21,199)
    f = f[f.LONGITUDE.between(-125.5, -66) & f.LATITUDE.between(24, 50)]   # map frame only
    p = gpd.GeoSeries(gpd.points_from_xy(f.LONGITUDE, f.LATITUDE), crs=4326).to_crs(5070)
    a.scatter(p.x, p.y, s=0.05, color=BAD, lw=0, alpha=0.45, rasterized=True)
    return f"{n_all:,} large fires 2015–2024"


def map_eq(a):
    sys.path.insert(0, str(E1)); sys.path.insert(0, str(E1 / "figure_redesign"))
    import eq_common as EC, figures as F
    from shapely.geometry import Polygon as SP, MultiPolygon as SMP
    R = EC.regions()
    R["geometry"] = [SMP([SP(q.exterior) for q in getattr(g_, "geoms", [g_]) if q.area > 2e9]) for g_ in R.geometry]
    R.plot(ax=a, color=["#D2D2D2", "#ECECEC"], edgecolor="white", linewidth=0.9)
    b, A, U = F.load()
    ev = b.groupby("event").agg(lon=("ev_lon", "first"), lat=("ev_lat", "first"), mag=("mag", "first"))
    p = gpd.GeoSeries(gpd.points_from_xy(ev.lon, ev.lat), crs=4326).to_crs(5070)
    a.scatter(p.x, p.y, s=(ev.mag.to_numpy() - 4.2) ** 2 * 1.2, facecolor="none", edgecolor=INK, linewidth=0.35)
    for name, (lx, ly) in (("West", (-113, 40)), ("CEUS", (-90, 38))):
        q = gpd.GeoSeries(gpd.points_from_xy([lx], [ly]), crs=4326).to_crs(5070).iloc[0]
        a.text(q.x, q.y, name, fontsize=7.5, ha="center", va="center", color=INK, fontweight="bold",
               path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
    return f"{len(ev)} events 2000–2024"


CASES = [
    dict(name="Flood", glyph=glyph_flood, unit="Basin at evening t", y="Flood in the next 3 days?", model="LSTM", nreg="17 regions", icon=icon_lstm, io="weather, flow up to t", data="Caravan + HydroBASINS",
         years=(1982, 2018), train=(1982, 1997), cal=1998, score=(2007, 2018), tunit="region-year",
         risk="Floods not warned", L=r"$L=\#\{\mathrm{floods\ missed}\}\,/\,\#\{\mathrm{floods}\}$", map=map_flood,
         need="< 3 past years", alpha=0.3),
    dict(name="Wildfire", glyph=glyph_fire, unit="Fire at discovery", y="Grows to ≥ 100 acres?", model="XGBoost", nreg="9 areas", icon=icon_tree, io="location, date, fire weather", data="FPA-FOD + GACC",
         years=(1992, 2024), train=(1992, 2001), cal=2002, score=(2015, 2024), tunit="area-year",
         risk="Large fires not flagged", L=r"$L=\mathbf{1}\{Y\geq 100\,\mathrm{ac},\ \mathrm{not\ flagged}\}$", map=map_fire,
         need="< 3 past years", alpha=0.25),
    dict(name="Earthquake", glyph=glyph_quake, unit="Minutes after an event", y="Shaking at each place?", model="California IPE", nreg="2 regions", icon=icon_ipe, io="magnitude, distance", data="USGS DYFI + NSHM",
         years=(2000, 2024), train=None, cal=2000, score=(2007, 2024), tunit="event",
         risk="Places shaken above issued", L=r"$L=\mathrm{share}\{Y_s>\widehat{I}_s+\lambda\}$", map=map_eq,
         need="< 9 past events", alpha=0.1),
]

DY = -30.0                                                        # panels b-d sit below panel a
for i, c in enumerate(CASES):
    x0 = i * (CW + GAP); xc = x0 + CW / 2
    ax.text(x0 + 1.5, 99.5, "bcd"[i], fontproperties=head_font(True), ha="left", va="center", color=INK)
    ax.text(x0 + 1.5 + HDX, 99.5, c["name"], fontproperties=head_font(False), ha="left", va="center", color=INK)
    # a new decision unit, outcome unknown
    Y = lambda y: y + DY
    rbox(x0 + 1.5, Y(113), CW - 3, 13, fc="white", ec=FRAME, lw=1.3)
    c["glyph"](x0 + 4.5, Y(119.5)); question(x0 + 15.5, Y(121.5))
    ax.text(x0 + 19, Y(122.0), c["unit"], fontsize=8.5, ha="left", va="center", color=INK)
    ax.text(x0 + 19, Y(117.0), c["y"], fontsize=8.5, ha="left", va="center", color=INK)
    vline(xc, Y(113), Y(109))
    # the GeoAI base model (cartoon)
    rbox(x0 + 1.5, Y(97), CW - 3, 12, fc="white", ec=FRAME, lw=1.3)
    c["icon"](x0 + 5, Y(103))
    ax.text(x0 + 18, Y(104.9), c["model"], fontsize=9, fontweight="bold", ha="left", va="center", color=INK)
    ax.text(x0 + 18, Y(100.6), c["io"], fontsize=7.4, ha="left", va="center", color=MUTED)
    vline(xc, Y(97), Y(93))
    # the risk to control
    rbox(x0 + 1.5, Y(79), CW - 3, 14, fc="white", ec=GEO, lw=1.3)
    ax.text(xc, Y(88.6), c["risk"], fontsize=9, fontweight="bold", ha="center", va="center", color=INK)
    ax.text(xc, Y(83.0), c["L"], fontsize=8.0, ha="center", va="center", color=INK)
    # GeoCRC; defer or act
    vline(xc, Y(79), Y(74.7), head=False)
    rbox(xc - 18, Y(69), 36, 5.7, r=1.6, fc=GEO_FILL, ec="none")
    ax.text(xc, Y(71.85), f"GeoCRC ({c['nreg']})", fontsize=9, fontweight="bold", ha="center", va="center", color=GEO)
    xl, xr = x0 + 11, x0 + CW - 17
    ax.plot([xc, xc], [Y(69), Y(66.5)], color=FRAME, lw=1.4)
    ax.plot([xl, xl, xr], [Y(62.6), Y(66.5), Y(66.5)], color=FRAME, lw=1.4); ax.plot([xr, xr], [Y(66.5), Y(62.6)], color=GEO, lw=1.4)
    ax.add_patch(Polygon([(xl - 1.2, Y(62.6)), (xl, Y(60.8)), (xl + 1.2, Y(62.6))], fc=FRAME, ec="none"))
    ax.add_patch(Polygon([(xr - 1.2, Y(62.6)), (xr, Y(60.8)), (xr + 1.2, Y(62.6))], fc=GEO, ec="none"))
    rbox(xl - 7, Y(55), 14, 5.6, r=1.4, fc="#E4E4E4", ec="none")
    ax.text(xl, Y(57.8), "Defer", fontsize=9, color=HOLD, ha="center", va="center", fontweight="bold")
    ax.text(xl, Y(52.6), f"too little\nhistory\n({c['need']})", fontsize=7.2, color=HOLD, ha="center", va="top", linespacing=1.1)
    rbox(xr - 7, Y(55), 14, 5.6, r=1.4, fc=GEO_FILL, ec="none")
    ax.text(xr, Y(57.8), "Act", fontsize=9, color=GEO, ha="center", va="center", fontweight="bold")
    rbox(xr - 16, Y(39.5), 32, 13, fc="white", ec=GEO, lw=1.3)
    ax.text(xr, Y(48.4), "Guarantee:", fontsize=8.0, fontweight="bold", ha="center", va="center", color=INK)
    ax.text(xr, Y(43.4), f"expected risk ≤ α = {c['alpha']:g}\nin every region", fontsize=7.8, ha="center", va="center", color=INK,
            linespacing=1.1)

# ---------------- panel a: the data sets, their regions and the time-forward design ----------------
ax.plot([1.5, W - 1.5], [103.5, 103.5], color="#D0D0D0", lw=0.8)
ax.text(1.5, H - 3.5, "a", fontproperties=head_font(True), ha="left", va="center", color=INK)
ax.text(1.5 + HDX, H - 3.5, "Data sets, regions and time-forward design", fontproperties=head_font(False), ha="left",
        va="center", color=INK)
for i, c in enumerate(CASES):
    x0 = i * (CW + GAP); xc = x0 + CW / 2
    mp = fig.add_axes([(x0 + 3) / W, (127.5 - Y0) / HF, (CW - 6) / W, 21 / HF]); lab = c["map"](mp); mp.set_aspect("equal"); mp.axis("off")
    ax.text(xc, 126.6, f"{c['name']}: {lab}", fontsize=7.8, ha="center", va="top", color=INK)
    y0_, y1_ = c["years"]; tx0, tx1 = x0 + 6.0, x0 + CW - 6.0
    tx = lambda yy: tx0 + (yy - y0_) / (y1_ + 1 - y0_) * (tx1 - tx0)
    by = 111.0
    if c["train"]:
        ax.add_patch(Rectangle((tx(c["train"][0]), by), tx(c["train"][1] + 1) - tx(c["train"][0]), 4.0, fc="#BDBDBD", ec="none"))
        ax.text((tx(c["train"][0]) + tx(c["train"][1] + 1)) / 2, by + 2.0, "train", fontsize=7, ha="center", va="center", color=INK)
    ax.add_patch(Rectangle((tx(c["cal"]), by), tx(c["score"][0]) - tx(c["cal"]), 4.0, fc="#B9C8E6", ec="none"))
    ax.text((tx(c["cal"]) + tx(c["score"][0])) / 2, by + 2.0, "calibrate", fontsize=7, ha="center", va="center", color=GEO)
    ax.add_patch(Rectangle((tx(c["score"][0]), by), tx(c["score"][1] + 1) - tx(c["score"][0]), 4.0, fc=GEO, ec="none"))
    ax.text((tx(c["score"][0]) + tx(c["score"][1] + 1)) / 2, by + 2.0, "test", fontsize=7, ha="center", va="center", color="white")
    for yy in sorted({y0_, c["cal"], c["score"][0], y1_}):
        ax.text(tx(yy) if yy != y1_ else tx(y1_ + 1), by + 4.6, str(yy), fontsize=6.8, ha="center", va="bottom", color=INK)

out = HERE / "components"
for ext in ("svg", "pdf"):
    fig.savefig(out / f"c11_design.{ext}", transparent=True)
fig.savefig(out / "c11_design.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(out / "c11_design.png", dpi=300, transparent=True)
print(f"{W:.0f} x {H:.0f} mm")
