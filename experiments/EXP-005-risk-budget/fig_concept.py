"""Figure 1 (concept): from a GeoAI flood forecast to a regionally risk-controlled alert, with one real example.
a the 17 HydroBASINS level-3 study regions and 1,207 gauges (REAL), zoomed to Black River above Malaga, NM (Rio Grande
  region): observed flow up to evening t = 11 Sep 2013 and the LSTM forecast of the highest flow of the next three days
  (REAL, Caravan + EXP-003 LSTM, local data root);
b the deployment question: one national alert level does not alert and misses the flood two days later (REAL numbers);
c GeoCRC: the forecaster calibrates the alert level region by region; with enough earlier years the level keeps the share
  of missed floods <= alpha on average (action arm, REAL Rio Grande curves and results), with too few it defers and more
  data are collected (deferral arm).
Icons: brain = "Brain" by Cuputo, Noun Project (icons/brain.svg; CC BY 3.0 unless licensed); the forecaster is drawn here.
Output: figures/concept.{pdf,png}. Run from this folder with PYTHONPATH=../../src."""
import math, os, re
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Polygon, PathPatch, FancyBboxPatch, Ellipse, ConnectionPatch, FancyArrowPatch
from matplotlib.path import Path as MPath
from regimecrc.figstyle import (style, KNOWN, LATER, TICK, ZONE_TXT, DECIDE, HOLD, OK, BAD, ALPHA_RED, GEO_BLUE, NAT_GREY,
                                REGION_COLS, FORECAST)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXP3 = ROOT / "experiments" / "EXP-003-flood-lstm"
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset")) / "caravan"
GAUGE, RIO, T = "hysets_08405500", "7030049270", pd.Timestamp("2013-09-11")
ALPHA, B = 0.3, 1.0
NEED = math.ceil(B / ALPHA - 1)                                     # 3 earlier years needed at alpha = 0.3
ex = pd.read_csv(EXP3 / "fig_extract_example.csv")
Q2, Q2P, FC = float(ex.q2.iloc[0]), float(ex.q2p.iloc[0]), float(ex.fc.iloc[0])
M_GEO, M_NAT, N_PAST = float(ex.m_reg.iloc[0]), float(ex.m_nat.iloc[0]), int(ex.n_past.iloc[0])
FC_M = FC / Q2P                                                     # forecast as a multiple of the model's 2-year flow
ARM, ARM_DEF, BOX, WATERC = "#8FB0DD", "#BDBDBD", "#C4C4C4", "#4F8FC9"

style()
W, H = 180, 124                                                     # mm; one data unit = 1 mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def mm_axes(x, y, w, h):
    """An axes placed in mm on the canvas."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def box(x, y, w, h, ec=BOX, fc="white", lw=0.8, r=3.0, z=0, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **kw))


def head(x, y, letter, title):
    ax.text(x, y, letter, fontsize=9, fontweight="bold", va="baseline")
    ax.text(x + 4.2, y, title, fontsize=7.2, fontweight="bold", va="baseline")


def svg_path(file):
    """All <path> elements of an SVG icon as one matplotlib Path (y up), normalised to a unit-height box."""
    txt = Path(file).read_text()
    verts, codes = [], []
    for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', txt):
        tok = re.findall(r"[MmLlHhVvCcSsQqZz]|-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
        i, cmd, cur, start, lastc = 0, None, np.zeros(2), np.zeros(2), None
        num = lambda: float(tok[i])
        while i < len(tok):
            if re.match(r"[A-Za-z]", tok[i]):
                cmd = tok[i]; i += 1
                if cmd in "Zz":
                    verts.append(start.copy()); codes.append(MPath.CLOSEPOLY); cur = start.copy(); lastc = None
                    continue
            rel = cmd.islower(); c = cmd.upper()
            take = lambda k: np.array([float(t) for t in tok[i:i + k]])
            if c == "M":
                p = take(2) + (cur if rel else 0); i += 2
                verts.append(p); codes.append(MPath.MOVETO); cur = start = p; lastc = None
                cmd = "l" if rel else "L"
            elif c == "L":
                p = take(2) + (cur if rel else 0); i += 2; verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c in "HV":
                v = float(tok[i]); i += 1
                p = cur.copy(); k = 0 if c == "H" else 1; p[k] = v + (cur[k] if rel else 0)
                verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c == "C":
                a = take(6).reshape(3, 2) + (cur if rel else 0); i += 6
                verts += list(a); codes += [MPath.CURVE4] * 3; lastc = a[1]; cur = a[2]
            elif c == "S":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4
                c1 = 2 * cur - lastc if lastc is not None else cur.copy()
                verts += [c1, a[0], a[1]]; codes += [MPath.CURVE4] * 3; lastc = a[0]; cur = a[1]
            elif c == "Q":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4
                verts += [a[0], a[1]]; codes += [MPath.CURVE3] * 2; lastc = None; cur = a[1]
    v = np.array(verts) * [1, -1]
    lo, hi = v.min(0), v.max(0)
    return MPath((v - lo) / (hi - lo)[1], codes), (hi - lo)[0] / (hi - lo)[1]


def icon(path_aspect, cx, cy, h, color=KNOWN, z=6):
    p, asp = path_aspect
    v = p.vertices * h + [cx - asp * h / 2, cy - h / 2]
    ax.add_patch(PathPatch(MPath(v, p.codes), fc=color, ec="none", zorder=z))


def forecaster(cx, cy, h, z=6):
    """A forecaster in a lab coat, drawn as a black glyph of height h centred at (cx, cy)."""
    s = h / 10.0; base = cy - h / 2
    ax.add_patch(Circle((cx, base + 7.6 * s), 1.75 * s, fc=KNOWN, ec="none", zorder=z))                       # head
    ax.add_patch(FancyBboxPatch((cx - 3.4 * s, base), 6.8 * s, 5.2 * s, boxstyle=f"round,pad=0,rounding_size={2.2 * s}",
                                fc=KNOWN, ec="none", zorder=z))                                                 # shoulders
    ax.add_patch(Rectangle((cx - 3.4 * s, base), 6.8 * s, 2.0 * s, fc=KNOWN, ec="none", zorder=z))
    ax.add_patch(Polygon([(cx - 1.25 * s, base + 5.2 * s), (cx, base + 2.6 * s), (cx + 1.25 * s, base + 5.2 * s)], fc="white",
                         ec="none", zorder=z + 1))                                                              # coat collar
    ax.plot([cx, cx], [base + 0.2 * s, base + 2.6 * s], color="white", lw=0.6, zorder=z + 1)
    ax.add_patch(Rectangle((cx + 1.2 * s, base + 2.2 * s), 1.3 * s, 0.9 * s, fc="white", ec="none", zorder=z + 1))  # pocket
    ax.add_patch(Circle((cx - 0.7 * s, base + 7.7 * s), 0.55 * s, fc="none", ec="white", lw=0.6, zorder=z + 1))    # glasses
    ax.add_patch(Circle((cx + 0.7 * s, base + 7.7 * s), 0.55 * s, fc="none", ec="white", lw=0.6, zorder=z + 1))


def database(cx, cy, w, h, color=HOLD, z=6):
    for k in range(3):
        y0 = cy - h / 2 + k * h / 3
        ax.add_patch(Rectangle((cx - w / 2, y0), w, h / 3 * 0.78, fc=color, ec="none", zorder=z))
        ax.add_patch(Ellipse((cx, y0 + h / 3 * 0.78), w, h * 0.16, fc=color, ec="white", lw=0.5, zorder=z + 1))
    ax.add_patch(Ellipse((cx, cy - h / 2), w, h * 0.16, fc=color, ec="none", zorder=z))


def arm(points, color, lw=4.2, z=2, hatch=False):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, solid_joinstyle="miter", solid_capstyle="butt", zorder=z)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    ax.add_patch(FancyArrowPatch((x0, y0), (x1 + 2.6 * np.sign(x1 - x0), y1), arrowstyle="-|>,head_width=0.45,head_length=0.6",
                                 mutation_scale=9, color=color, lw=0, zorder=z))


BRAIN = svg_path(HERE / "icons" / "brain.svg")

# ================= a: one gauge on its river, fanned out into its record (REAL) =================
box(1, 60, 117, 60)
head(3, 114.5, "a", "A GeoAI forecast at one gauge")
RIV = DATA / "rivers"                                               # USGS NLDI / NHDPlus (data/MANIFEST.md D003b)
cat = gpd.read_file(RIV / "basin_08405500.geojson").to_crs("ESRI:102008")
up = gpd.read_file(RIV / "upstream_08405500.geojson").to_crs("ESRI:102008")
down = gpd.read_file(RIV / "downstream_08405500.geojson").to_crs("ESRI:102008")
bas = pd.read_csv(DATA / "basins.csv", usecols=["gauge_id", "gauge_lat", "gauge_lon"])
gb_ = bas[bas.gauge_id == GAUGE]
gx, gy = gpd.GeoSeries(gpd.points_from_xy(gb_.gauge_lon, gb_.gauge_lat), crs=4326).to_crs("ESRI:102008").iloc[0].coords[0]
cz = mm_axes(3, 64, 44, 44)
cat.plot(ax=cz, color="#EEF2EA", edgecolor="#8FA382", linewidth=0.8)
up.plot(ax=cz, color=WATERC, linewidth=0.4)
down.plot(ax=cz, color=WATERC, linewidth=1.5)
bx0, by0 = np.minimum(cat.total_bounds[:2], down.total_bounds[:2]); bx1, by1 = np.maximum(cat.total_bounds[2:], down.total_bounds[2:])
cz.set_xlim(bx0 - 3e3, bx1 + 3e3); cz.set_ylim(by0 - 3e3, by1 + 3e3); cz.set_aspect("equal", adjustable="datalim"); cz.axis("off")
cz.plot(gx, gy, marker="o", ms=5.0, mfc=KNOWN, mec="white", mew=0.8, zorder=6)
cz.annotate("gauge", (gx, gy), xytext=(-6, 5), textcoords="offset points", fontsize=5.6, fontweight="bold", ha="right", va="bottom")
dx, dyy = down.geometry.iloc[int(len(down) * 0.6)].coords[0]
cz.text(dx - 3e3, dyy, "Pecos\nRiver", fontsize=5.4, color="#2E6DA4", fontstyle="italic", ha="right", va="center", linespacing=1.0)
c2 = cat.geometry.iloc[0].representative_point()
cz.text(c2.x, cat.total_bounds[1] - 2.5e3, "Black River catchment, 962 km²", fontsize=5.2, color="#5F7351", ha="center", va="top")
x0_, y0_ = cz.get_xlim()[0] + 2e3, cz.get_ylim()[0] + 2e3                                   # 20 km scale bar
cz.plot([x0_, x0_ + 20e3], [y0_, y0_], color=KNOWN, lw=0.8)
cz.text(x0_ + 10e3, y0_ + 1.5e3, "20 km", fontsize=5.0, ha="center", va="bottom")
fig.canvas.draw()
GX, GY = ax.transData.inverted().transform(cz.transData.transform((gx, gy)))                 # the gauge on the canvas (mm)

# the gauge's record fanned out into one line: daily flow over the 15 earlier water years and the current year up to t
q = pd.read_parquet(DATA / "pred.parquet", filters=[("gauge_id", "==", GAUGE)])
T0 = pd.Timestamp(f"{2013 - N_PAST - 1}-10-01")                     # start of the 15 earlier water years (WY1998)
rec = q[(q.date >= T0) & (q.date <= T)].sort_values("date")
X0, X1, FAN = 66, 115, "#9DB6D3"
lc = mm_axes(X0, 91, X1 - X0, 17)
lc.axvspan(pd.Timestamp("2012-10-01"), T, color="#E3ECF6", lw=0, zorder=0)
lc.plot(rec.date, rec.q_obs.clip(lower=0.01), color="#5B86B8", lw=0.45, zorder=2)          # gauge resolution 0.01 mm/day
fl = rec[rec.q_obs > Q2]
lc.scatter(fl.date, fl.q_obs, s=7, color=ZONE_TXT, lw=0, zorder=4)
lc.axhline(Q2, color=ZONE_TXT, lw=0.6, zorder=3)
lc.text(pd.Timestamp("2009-12-01"), Q2 * 1.25, "flood level", color=ZONE_TXT, fontsize=5.0, va="bottom")
lc.set_yscale("log"); lc.set_ylim(0.007, 5); lc.set_xlim(T0, T + pd.Timedelta(days=40))
lc.set_yticks([0.01, 1]); lc.set_yticklabels(["0.01", "1"]); lc.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
lc.set_xticks([pd.Timestamp(f"{y}-01-01") for y in (1998, 2003, 2008, 2013)]); lc.set_xticklabels(["1998", "2003", "2008", "2013"])
lc.tick_params(labelsize=5.0, length=2); lc.set_ylabel("mm/day", fontsize=5.0, labelpad=1)
ax.text(X0, 109.6, f"daily flow at the gauge, Oct {T0.year} to t", fontsize=5.4, fontweight="bold", va="bottom")
ax.text(X1, 109.6, f"red: {len(fl)} flood days", fontsize=5.0, color=ZONE_TXT, ha="right", va="bottom")
fig.canvas.draw()
for yy in (1.0, 0.0):                                               # the fan from the gauge to its record
    ax.plot([GX + 1.4, X0 - 6.5], [GY, ax.transData.inverted().transform(lc.transAxes.transform((0, yy)))[1]], color=FAN, lw=0.6,
            zorder=0.6)
ya, yb = (ax.transData.inverted().transform(lc.transAxes.transform((0, v)))[1] for v in (1.0, 0.0))
ax.add_patch(Polygon([(GX + 1.4, GY), (X0 - 6.5, ya), (X0 - 6.5, yb)], closed=True, fc="#E8EFF7", ec="none", zorder=0.4))

p = q[(q.date >= T - pd.Timedelta(days=21)) & (q.date <= T + pd.Timedelta(days=3))].copy()
p["d"] = (p.date - T).dt.days
hy = mm_axes(72, 65.5, 43, 15.5)
hy.add_patch(Rectangle((0, 0.003), 3, 10, fc="#EFEFEF", lw=0, zorder=0))
known, later = p[p.d <= 0], p[p.d >= 0]
hy.plot(known.d, known.q_obs.clip(lower=0.004), color=KNOWN, lw=1.0, zorder=3)
hy.plot(later.d, later.q_obs.clip(lower=0.004), color=LATER, lw=1.0, ls=(0, (2, 1.2)), zorder=2)
hy.axhline(Q2, color=ZONE_TXT, lw=0.7, zorder=1)
hy.text(-20.5, Q2 * 1.15, "flood level", color=ZONE_TXT, fontsize=5.0, va="bottom")
hy.scatter([1.5], [FC], s=20, zorder=5, **FORECAST)
hy.annotate("LSTM forecast: highest\nflow of the next 3 days", (1.5, FC), xytext=(-9, -1), textcoords="offset points",
            fontsize=5.0, ha="right", va="center", linespacing=1.05)
hy.text(2.6, later.q_obs.max() * 1.05, "afterwards", fontsize=5.0, color=LATER, ha="right", va="bottom")
hy.axvline(0, color="#555", lw=0.6)
hy.set_yscale("log"); hy.set_ylim(0.003, 4); hy.set_xlim(-21, 3.4)
hy.set_yticks([0.01, 1]); hy.set_yticklabels(["0.01", "1"]); hy.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
hy.set_xticks([-20, -10, 0]); hy.set_xticklabels(["t − 20 d", "t − 10 d", "t"]); hy.tick_params(labelsize=5.0, length=2)
hy.set_ylabel("mm/day", fontsize=5.0, labelpad=1)
ax.text(X0, 83.2, "the last 20 days, up to evening t", fontsize=5.4, fontweight="bold", va="bottom")
for xa, xb in ((T - pd.Timedelta(days=21), 0.0), (T + pd.Timedelta(days=3), 1.0)):   # zoom from the record's end to the last days
    ax.add_artist(ConnectionPatch((mpl.dates.date2num(xa), 0.007), (xb, 1.0), coordsA=lc.transData, coordsB=hy.transAxes,
                                  color="#A8A8A8", lw=0.5, ls=(0, (2, 2)), zorder=1))
icon(BRAIN, 112.0, 85.4, 4.0)                                       # the GeoAI model
ax.text(109.2, 85.4, "LSTM", fontsize=5.6, fontweight="bold", ha="right", va="center")
ax.add_patch(FancyArrowPatch((112.0, 83.2), (111.6, 80.4), arrowstyle="-|>", mutation_scale=5, color="#777", lw=0.6, zorder=6))

# ================= b: the deployment question =================
OB = 8                                                              # b sits in a box as tall as a
box(121, 60, 58, 60)
head(123, 106.5 + OB, "b", "Raw forecast ≠ safe alert")
forecaster(130, 96.5 + OB, 9.5)
ax.add_patch(FancyBboxPatch((139, 95.0 + OB), 37, 8.0, boxstyle="round,pad=0.3,rounding_size=2.5", fc="#F3F3F3", ec="none", zorder=2))
ax.add_patch(Polygon([(139.3, 96.5 + OB), (136.5, 95.2 + OB), (139.3, 98.5 + OB)], fc="#F3F3F3", ec="none", zorder=2))
ax.text(157.5, 99.0 + OB, "ALERT for the next three days?", fontsize=6.2, fontweight="bold", color=KNOWN, ha="center", va="center")
sc = mm_axes(125, 79, 50, 5)                                        # the forecast against one national alert level
sc.set_xlim(0, 1.2); sc.set_ylim(-1, 1); sc.axis("off")
sc.hlines(0, 0, 1.2, color="#D0D0D0", lw=2.0); sc.vlines(M_NAT, -0.8, 0.8, color=NAT_GREY, lw=1.4)
sc.scatter([FC_M], [0], s=18, zorder=5, **FORECAST)
for v in (0, 0.5, 1.0):
    sc.text(v, -1.6, f"{v:g}", fontsize=5.0, ha="center", va="top")
ax.text(150, 74.6, "forecast and alert level, × model's 2-year flow", fontsize=5.0, ha="center", va="top", color="#555")
ax.text(125 + 50 * M_NAT / 1.2, 84.8, "national", fontsize=5.0, color=NAT_GREY, ha="center", va="bottom")
ax.text(125, 93.0, f"one national alert level m = {M_NAT:.2f}:", fontsize=5.6, va="center")
ax.text(125, 89.8, f"forecast {FC_M:.2f} < {M_NAT:.2f} → no alert", fontsize=5.6, va="center")
ax.text(125, 69.0, "→ flood 2 days later missed ✗", fontsize=6.0, fontweight="bold", color=BAD, va="center")
ax.text(125, 64.6, "Rio Grande, 2007–2018: 63% of floods missed (α = 0.3)", fontsize=5.2, color="#555", va="center")

# ================= c: GeoCRC, region by region (REAL curves and results) =================
box(1, 2, 178, 55)
head(3, 51.5, "c", "GeoCRC: the forecaster sets the alert level region by region")
forecaster(10, 37, 10)
ax.text(10, 30.6, "forecaster", fontsize=5.2, color="#555", ha="center", va="top")
cv = pd.read_csv(EXP3 / "fig_extract_curves.csv", dtype={"region": str})
past = cv[(cv.region == RIO) & (cv.wy < 2013)]; n = past.wy.nunique()
cu = mm_axes(22, 12, 27, 23)
for _, gg in past.groupby("wy"):
    cu.plot(gg.m, gg.loss, color=REGION_COLS[0], lw=0.35, alpha=0.35, drawstyle="steps-post")
corr = past.groupby("m").loss.sum().add(B).div(n + 1)
cu.plot(corr.index, corr.values, color=REGION_COLS[0], lw=1.5, drawstyle="steps-post")
cu.axhline(ALPHA, color=ALPHA_RED, lw=0.7, ls="--")
cu.scatter([M_GEO], [ALPHA], s=12, color=REGION_COLS[0], zorder=5)
cu.annotate(f"m = {M_GEO:.2f}", (M_GEO, ALPHA), xytext=(-2, 9), textcoords="offset points", fontsize=5.6, fontweight="bold",
            color=REGION_COLS[0], ha="center", bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
cu.text(1.9, ALPHA + 0.03, "α", color=ALPHA_RED, fontsize=6.0, ha="right", va="bottom")
cu.set_xscale("log"); cu.set_xlim(0.1, 2); cu.set_ylim(0, 1)
cu.set_xticks([0.1, 0.3, 1]); cu.set_xticklabels(["0.1", "0.3", "1"]); cu.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
cu.set_yticks([0, 0.5, 1]); cu.tick_params(labelsize=5.0, length=2)
cu.set_xlabel("alert level m", fontsize=5.4, labelpad=1); cu.set_ylabel("share missed", fontsize=5.4, labelpad=1)
ax.text(22, 45.0, f"Rio Grande, {n} earlier years", fontsize=5.8, fontweight="bold", color=REGION_COLS[0], va="bottom")
ax.text(22, 43.6, "thin: each year; bold: their mean\nplus one year with every flood missed", fontsize=5.0,
        color="#555", va="top", linespacing=1.15)
# the check: is there enough history in this region?
box(55, 18, 23, 17, ec=BAD, lw=0.9, r=2.5)
ax.text(66.5, 26.5, "earlier years in\nthe region\n≥ B/α − 1 ?", fontsize=5.8, fontweight="bold", ha="center", va="center",
        linespacing=1.15)
ax.text(66.5, 16.2, f"{NEED} at α = 0.3", fontsize=5.2, color="#555", ha="center", va="top")
# action arm: enough history -> alert level with a risk guarantee
arm([(78, 30), (92, 30), (92, 40), (118, 40)], ARM)
ax.text(80, 42.0, f"yes ({n} years)", fontsize=6.0, fontweight="bold", color=GEO_BLUE, va="bottom")
ax.text(97, 43.2, "alert level from earlier years", fontsize=5.2, color="#555", va="bottom")
box(122, 27.5, 55, 20.5, ec=GEO_BLUE, lw=0.9, r=2.5)
ax.add_patch(Rectangle((124.5, 40.0), 15, 5.4, fc=DECIDE, lw=0, zorder=2))
ax.text(132, 42.7, "▼ ALERT", color="white", fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=3)
ax.text(142, 42.7, f"forecast {FC_M:.2f} ≥ {M_GEO:.2f}: warned ✓", fontsize=5.4, color=OK, fontweight="bold",
        va="center")
ax.text(124.5, 36.2, "✓ floods missed ≤ α on average in every region", fontsize=5.8, fontweight="bold", color=KNOWN, va="center")
ax.text(124.5, 33.4, "Rio Grande 2007–2018: 16% missed, at 56 alert days per\nbasin-year (one national level: 63%, 4.5 days)",
        fontsize=5.0, color="#555", va="top", linespacing=1.15)
# deferral arm: too little history -> defer and collect more data
arm([(78, 22), (92, 22), (92, 12), (118, 12)], ARM_DEF)
ax.text(80, 8.6, f"no (< {NEED} years)", fontsize=6.0, fontweight="bold", color=HOLD, va="top")
ax.text(97, 14.6, "no guarantee possible yet", fontsize=5.2, color="#555", va="bottom")
box(122, 5, 55, 16, ec=HOLD, lw=0.9, r=2.5)
ax.add_patch(Rectangle((124.5, 13.0), 15, 5.4, fc="white", ec=HOLD, lw=0.6, hatch="////", zorder=2))
ax.text(132, 15.7, "DEFER", color=HOLD, fontsize=5.8, fontweight="bold", ha="center", va="center", zorder=3,
        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
ax.text(142, 15.7, "no automatic alert; the forecaster\ndecides with local knowledge", fontsize=5.2, color="#333", va="center",
        linespacing=1.15)
database(171, 9.5, 5.0, 6.0)
ax.text(124.5, 8.4, "collect more years of data in the region", fontsize=5.6, fontweight="bold", color=HOLD, va="center")

out = HERE / "out"   # draft only: figures/concept.pdf is now Xiayin's hand-assembled Figure 1 (Affinity), never overwrite it
fig.savefig(out / "concept_draft.png", dpi=300); fig.savefig(out / "concept_draft.pdf")
