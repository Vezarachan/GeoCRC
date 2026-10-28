"""Experimental design figure (main-text Figure 3): the three cases side by side, in the order of a decision and in the
style of Figure 1 (figures/concept.pdf).
  a  data sets on REAL maps of their regions (HydroBASINS level-3 regions, GACCs, NSHM West / CEUS; shades only tell
     regions apart) and the time-forward design (train, calibrate, test);
  b-d  per hazard, top to bottom: a new decision unit with an unknown outcome Y -> the GeoAI base model -> the loss L that
     is controlled (a share in all three cases) -> GeoCRC in its regions -> defer (too little history in the region) or
     act; at the bottom the promise: expected loss <= alpha in each region, over future units (or defer), i.e. a
     per-region average over units, not a per-unit guarantee.
Facts from EXP-003 (flood), EXP-004 (wildfire), EXP-001 (earthquake). House figure standard (2026-10-28): Aptos only,
drawn at the printed width (180 mm), headings 9 pt, body 7 pt, nothing below 6.5 pt, no explanatory text (the caption
carries it). Output: components/c11_design.{svg,pdf,tiff,png} (copied to figures/design.{pdf,png} for Figure 3).
Run with PYTHONPATH=../../src."""
import os, sys, re
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, PathPatch, Rectangle
from matplotlib.path import Path as MPath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
from regimecrc.figstyle import style, head_font, head_dx, BODY_PT, SMALL_PT
style()                                                          # Aptos text and mathtext, fonts embedded (type 42)
HDX = head_dx() * 25.4 / 72                                      # letter-to-title gap in mm
E1, E4 = HERE.parent / "EXP-001-earthquake-ipe", HERE.parent / "EXP-004-fpa-fod"
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
INK, MUTED, FRAME, HOLD = "#1A1A1A", "#6B6B6B", "#9A9A9A", "#8A8A8A"
GEO, GEO_FILL, BAD = "#1F4E99", "#DCE6F4", "#B2282B"
W, H = 180.0, 129.0                                              # mm at print; the layout below is written top-down
GAP = 3.0; CW = (W - 2 * GAP) / 3
LW = 1.2                                                         # frames and arrows (pt)

fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
T = lambda t: H - t                                              # mm from the top edge -> y


def rbox(x0, y0, w, h, r=2.2, **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw))


def vline(x, y0, y1, col=FRAME, lw=LW, head=True):
    ax.plot([x, x], [y0, y1 + (1.3 if head else 0)], color=col, lw=lw, solid_capstyle="butt")
    if head:
        ax.add_patch(Polygon([(x - 1.0, y1 + 1.5), (x, y1), (x + 1.0, y1 + 1.5)], fc=col, ec="none"))


def mm(t):
    """Width of a drawn text in mm (one data unit of `ax` is 1 mm)."""
    return t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4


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
    ax.add_patch(Polygon(flame(x + 4.5, y - 4.2, 6.4, 8.4, 0.9), closed=True, fc="#E8A08A", ec=BAD, lw=1.0, joinstyle="round"))
    ax.add_patch(Polygon(flame(x + 4.6, y - 3.7, 3.2, 4.6, 0.4), closed=True, fc="#F6D2B8", ec="none"))


def glyph_quake(x, y):
    xs = np.linspace(0, 9, 90); amp = np.exp(-((xs - 4.5) / 1.6) ** 2) * 3.2 + 0.25
    ax.plot(x + xs, y + amp * np.sin(xs * 9), color=INK, lw=1.0)


def question(x, y):
    ax.text(x, y, "?", fontsize=10, fontweight="bold", color=BAD, ha="center", va="center")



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
    ax.text(x + 9.6, y - 3, "R", fontsize=SMALL_PT, ha="left", va="center", color=INK)
    ax.text(x + 0.8, y + 3.6, "MMI", fontsize=SMALL_PT, ha="left", va="top", color=INK)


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
        a.text(q.x, q.y, name, fontsize=SMALL_PT, ha="center", va="center", color=INK, fontweight="bold",
               path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    return f"{len(ev)} events 2000–2024"


CASES = [
    dict(name="Flood", glyph=glyph_flood, unit="Basin at evening t", y="Flood in the next 3 days?", model="LSTM", nreg="17 regions", icon=icon_lstm, io="weather, flow up to t", data="Caravan + HydroBASINS",
         years=(1982, 2018), train=(1982, 1997), cal=1998, score=(2007, 2018), tunit="region-year",
         loss="Floods not warned", L=r"$L=\#\{\mathrm{floods\ missed}\}\,/\,\#\{\mathrm{floods}\}$", map=map_flood,
         need="< 3 past years with floods", alpha=0.3),
    dict(name="Wildfire", glyph=glyph_fire, unit="Fire at discovery", y="Grows to ≥ 100 acres?", model="XGBoost", nreg="9 areas", icon=icon_tree, io="location, date, fire weather", data="FPA-FOD + GACC",
         years=(1992, 2024), train=(1992, 2001), cal=2002, score=(2015, 2024), tunit="area-year",
         loss="Large fires not flagged", L=r"$L=\#\{\mathrm{large\ fires\ not\ flagged}\}\,/\,\#\{\mathrm{large\ fires}\}$",
         map=map_fire, need="< 3 past years", alpha=0.25),                    # R6 F2: a share, as for the other hazards
    dict(name="Earthquake", glyph=glyph_quake, unit="Minutes after an event", y="Shaking at each place?", model="California IPE", nreg="2 regions", icon=icon_ipe, io="magnitude, distance", data="USGS DYFI + NSHM",
         years=(2000, 2024), train=None, cal=2000, score=(2007, 2024), tunit="event",
         loss="Places shaken above issued", L=r"$L=\#\{\mathrm{places\ with}\ Y>Î+\lambda\}\,/\,\#\{\mathrm{places}\}$", map=map_eq,
         need="< 9 past events", alpha=0.1),
]

# ---------------- layout, mm from the top edge ----------------
TA, MAP0, MAP1, MAPLAB = 3.5, 7.0, 28.0, 29.0            # panel a: heading, map frame, map label (top)
BAR0, BAR1 = 36.8, 40.8                                  # time bar
SEP, TB = 44.5, 48.5                                     # rule between a and b-d; headings b-d
U0, U1 = 52.0, 64.0                                      # decision unit
M0, M1 = 67.5, 77.5                                      # base model
L0, L1 = 81.0, 92.0                                      # loss
P0, P1 = 95.0, 100.0                                     # GeoCRC
SPLIT, B0, B1 = 102.0, 105.5, 110.5                      # branch line; Defer / Act
N0 = 111.5                                               # defer note (top)
R0, R1 = 117.5, 127.5                                    # promise
SP_MM = 0.27 * BODY_PT * 25.4 / 72                       # a word space at body size


def head(x, t, letter, title):
    ax.text(x, T(t), letter, fontproperties=head_font(True), ha="left", va="center", color=INK)
    ax.text(x + HDX, T(t), title, fontproperties=head_font(False), ha="left", va="center", color=INK)


def arrowhead(x, y, col):
    ax.add_patch(Polygon([(x - 1.0, y + 1.5), (x, y), (x + 1.0, y + 1.5)], fc=col, ec="none"))


for i, c in enumerate(CASES):
    x0 = i * (CW + GAP); xc = x0 + CW / 2; bx, bw = x0 + 1.5, CW - 3
    head(x0 + 1.5, TB, "bcd"[i], c["name"])
    # a new decision unit, outcome unknown
    m = (U0 + U1) / 2
    rbox(bx, T(U1), bw, U1 - U0, fc="white", ec=FRAME, lw=LW)
    c["glyph"](x0 + 4.5, T(m)); question(x0 + 15.5, T(m) + 1.4)
    ax.text(x0 + 19, T(m) + 2.2, c["unit"], fontsize=BODY_PT, ha="left", va="center", color=INK)
    ax.text(x0 + 19, T(m) - 2.2, c["y"], fontsize=BODY_PT, ha="left", va="center", color=INK)
    vline(xc, T(U1), T(M0))
    # the GeoAI base model (cartoon)
    m = (M0 + M1) / 2
    rbox(bx, T(M1), bw, M1 - M0, fc="white", ec=FRAME, lw=LW)
    c["icon"](x0 + 5, T(m))
    ax.text(x0 + 19, T(m) + 2.0, c["model"], fontsize=BODY_PT, fontweight="bold", ha="left", va="center", color=INK)
    ax.text(x0 + 19, T(m) - 2.2, c["io"], fontsize=SMALL_PT, ha="left", va="center", color=MUTED)
    vline(xc, T(M1), T(L0))
    # the loss that is controlled
    m = (L0 + L1) / 2
    rbox(bx, T(L1), bw, L1 - L0, fc="white", ec=GEO, lw=LW)
    ax.text(xc, T(m) + 2.3, c["loss"], fontsize=BODY_PT, fontweight="bold", ha="center", va="center", color=INK)
    ax.text(xc, T(m) - 2.3, c["L"], fontsize=BODY_PT, ha="center", va="center", color=INK)
    # GeoCRC; defer or act
    vline(xc, T(L1), T(P0), head=False)
    rbox(xc - 15, T(P1), 30, P1 - P0, r=1.4, fc=GEO_FILL, ec="none")
    ax.text(xc, T((P0 + P1) / 2), f"GeoCRC ({c['nreg']})", fontsize=BODY_PT, fontweight="bold", ha="center", va="center",
            color=GEO)
    xl, xr = x0 + 11, x0 + CW - 17
    ax.plot([xc, xc], [T(P1), T(SPLIT)], color=FRAME, lw=LW)
    ax.plot([xl, xl, xr], [T(B0) + 1.3, T(SPLIT), T(SPLIT)], color=FRAME, lw=LW)
    ax.plot([xr, xr], [T(SPLIT), T(B0) + 1.3], color=GEO, lw=LW)
    arrowhead(xl, T(B0), FRAME); arrowhead(xr, T(B0), GEO)
    m = (B0 + B1) / 2
    rbox(xl - 6, T(B1), 12, B1 - B0, r=1.2, fc="#E4E4E4", ec="none")
    ax.text(xl, T(m), "Defer", fontsize=BODY_PT, color=HOLD, ha="center", va="center", fontweight="bold")
    ax.text(xl, T(N0), f"too little history\n({c['need']})", fontsize=SMALL_PT, color=HOLD, ha="center", va="top",
            linespacing=1.15)
    rbox(xr - 6, T(B1), 12, B1 - B0, r=1.2, fc=GEO_FILL, ec="none")
    ax.text(xr, T(m), "Act", fontsize=BODY_PT, color=GEO, ha="center", va="center", fontweight="bold")
    # the promise (R6 F2): per region, an average over future units, or the region is deferred
    m = (R0 + R1) / 2
    rbox(bx, T(R1), bw, R1 - R0, fc="white", ec=GEO, lw=LW)
    tb = ax.text(0, T(m) + 1.6, "Promise:", fontsize=BODY_PT, fontweight="bold", ha="left", va="center", color=INK)
    tr = ax.text(0, T(m) + 1.6, f"expected loss ≤ α = {c['alpha']:g}", fontsize=BODY_PT, ha="left", va="center", color=INK)
    w1 = mm(tb) + SP_MM + mm(tr)
    tb.set_x(xc - w1 / 2); tr.set_x(xc - w1 / 2 + mm(tb) + SP_MM)
    ax.text(xc, T(m) - 1.6, "in each region, over future units (or defer)", fontsize=BODY_PT, ha="center", va="center",
            color=INK)

# ---------------- panel a: the data sets, their regions and the time-forward design ----------------
ax.plot([1.5, W - 1.5], [T(SEP)] * 2, color="#D0D0D0", lw=0.8)
head(1.5, TA, "a", "Data sets, regions and time-forward design")
for i, c in enumerate(CASES):
    x0 = i * (CW + GAP); xc = x0 + CW / 2
    mp = fig.add_axes([(x0 + 3) / W, T(MAP1) / H, (CW - 6) / W, (MAP1 - MAP0) / H])
    lab = c["map"](mp); mp.set_aspect("equal"); mp.axis("off")
    style()                                              # the case modules imported by the maps reset the fonts
    ax.text(xc, T(MAPLAB), f"{c['name']}: {lab}", fontsize=BODY_PT, ha="center", va="top", color=INK)
    y0_, y1_ = c["years"]; tx0, tx1 = x0 + 3.5, x0 + CW - 3.5
    tx = lambda yy: tx0 + (yy - y0_) / (y1_ + 1 - y0_) * (tx1 - tx0)
    by, bh = T(BAR1), BAR1 - BAR0
    if c["train"]:
        ax.add_patch(Rectangle((tx(c["train"][0]), by), tx(c["train"][1] + 1) - tx(c["train"][0]), bh, fc="#BDBDBD", ec="none"))
        ax.text((tx(c["train"][0]) + tx(c["train"][1] + 1)) / 2, by + bh / 2, "train", fontsize=BODY_PT, ha="center",
                va="center", color=INK)
    ax.add_patch(Rectangle((tx(c["cal"]), by), tx(c["score"][0]) - tx(c["cal"]), bh, fc="#B9C8E6", ec="none"))
    ax.text((tx(c["cal"]) + tx(c["score"][0])) / 2, by + bh / 2, "calibrate", fontsize=BODY_PT, ha="center", va="center",
            color=GEO)
    ax.add_patch(Rectangle((tx(c["score"][0]), by), tx(c["score"][1] + 1) - tx(c["score"][0]), bh, fc=GEO, ec="none"))
    ax.text((tx(c["score"][0]) + tx(c["score"][1] + 1)) / 2, by + bh / 2, "test", fontsize=BODY_PT, ha="center",
            va="center", color="white")
    for yy in sorted({y0_, c["cal"], c["score"][0], y1_}):
        ax.text(tx(yy) if yy != y1_ else tx(y1_ + 1), by + bh + 0.6, str(yy), fontsize=SMALL_PT, ha="center",
                va="bottom", color=INK)

out = HERE / "components"
for ext in ("svg", "pdf"):
    fig.savefig(out / f"c11_design.{ext}", transparent=True)
fig.savefig(out / "c11_design.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(out / "c11_design.png", dpi=300, transparent=True)
for ext in ("pdf", "png"):                             # the manuscript figure (house name)
    fig.savefig(HERE.parents[1] / "figures" / f"fig_design.{ext}", dpi=600)
print(f"{W:.0f} x {H:.0f} mm")
