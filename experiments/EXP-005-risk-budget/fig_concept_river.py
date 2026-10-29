"""Figure 1 draft, river part (REAL): the Pecos River system with the 11 study gauges in it (USGS NLDI / NHDPlus, data/MANIFEST
D003c), and for one gauge (Black River above Malaga, NM) its flow since October 1997 drawn along the river: the time axis is a
smoothed copy of the Pecos offset to the east, running down the river to evening t = 11 Sep 2013 level with the gauge, and log
flow extends perpendicular to it (Caravan streamflow, local data root).
Output: out/concept_river.{png,pdf}. Run from this folder with PYTHONPATH=../../src."""
import os
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Wedge, Polygon
from shapely.ops import linemerge, unary_union
from scipy.ndimage import gaussian_filter1d
from paperfigs.figstyle import style, KNOWN, ZONE_TXT, GEO_BLUE

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
RIV = DATA / "rivers" / "pecos"
CRS = "ESRI:102008"
SEL, T = "08405500", pd.Timestamp("2013-09-11")
Q2 = float(pd.read_csv(ROOT / "experiments" / "EXP-003-flood-lstm" / "fig_extract_example.csv").q2.iloc[0])
WATER, LAND, LAND_EDGE = "#4F8FC9", "#EEF2EA", "#B7C6A8"
GAUGES = ["08377900", "08378500", "08379500", "08380500", "08390500", "08398500", "08401200", "08401900", "08405150", "08405500",
          "08408500"]

style()
W, H = 100, 128                                                     # mm; one data unit = 1 mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")

# ---------------- the river and the gauges ----------------
rd = lambda f: gpd.read_file(RIV / f).to_crs(CRS)
main = rd("mainstem_08412500.geojson")
bas = pd.read_csv(DATA / "basins.csv", usecols=["gauge_id", "gauge_name", "gauge_lat", "gauge_lon"])
bas["sid"] = bas.gauge_id.str.split("_").str[1]
bas = bas[bas.sid.isin(GAUGES)].copy()
pts = gpd.GeoDataFrame(bas, geometry=gpd.points_from_xy(bas.gauge_lon, bas.gauge_lat), crs=4326).to_crs(CRS)
g = pts[pts.sid == SEL].geometry.iloc[0]
top = pts[pts.sid == "08379500"].geometry.iloc[0]                      # Pecos near Anton Chico: the chart starts level with it

# the chart's baseline: the Pecos main stem, resampled every 1 km, smoothed (sd 40 km) and offset D to the east
ml = linemerge(unary_union(list(main.geometry)))
if ml.geom_type == "MultiLineString":
    ml = max(ml.geoms, key=lambda l: l.length)
c = np.asarray(ml.coords)[:, :2]
if c[0, 1] < c[-1, 1]:
    c = c[::-1]                                                        # north (upstream) to south
s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
sn = np.arange(0, s[-1], 1000.0)
rx, ry = gaussian_filter1d(np.interp(sn, s, c[:, 0]), 40), gaussian_filter1d(np.interp(sn, s, c[:, 1]), 40)
k = (ry <= top.y) & (ry >= g.y)
rx, ry = rx[k], ry[k]
tx, ty = np.gradient(rx), np.gradient(ry); nrm = np.hypot(tx, ty); tx, ty = tx / nrm, ty / nrm
nx, ny = -ty, tx                                                       # normal to the east of a south-flowing river
D, HM = 22e3, 95e3                                                     # offset of the baseline; height of the flow axis
bx, by = rx + D * nx, ry + D * ny
sb = np.r_[0, np.cumsum(np.hypot(np.diff(bx), np.diff(by)))]; sb /= sb[-1]
def at(u, h):
    """Point at time fraction u (0 = Oct 1997, 1 = t) and height h (m) above the baseline."""
    x_ = np.interp(u, sb, bx); y_ = np.interp(u, sb, by)
    a_ = np.interp(u, sb, nx); b_ = np.interp(u, sb, ny); n_ = np.hypot(a_, b_)
    return x_ + h * a_ / n_, y_ + h * b_ / n_

mp = fig.add_axes([1 / W, 1 / H, 98 / W, 112 / H])
for s_ in GAUGES:
    rd(f"basin_{s_}.geojson").plot(ax=mp, color=LAND, edgecolor=LAND_EDGE, linewidth=0.5, zorder=1)
for s_ in GAUGES:
    rd(f"upstream_{s_}.geojson").plot(ax=mp, color=WATER, linewidth=0.25, zorder=2)
    rd(f"downstream_{s_}.geojson").plot(ax=mp, color=WATER, linewidth=0.6, zorder=2)
main.plot(ax=mp, color=WATER, linewidth=1.6, zorder=3)
x0, y0, x1, y1 = pts.total_bounds
ex = at(np.linspace(0, 1, 50), HM)[0].max()
mp.set_ylim(y0 - 30e3, y1 + 18e3); mp.set_xlim(x0 - 60e3, ex + 30e3); mp.set_aspect("equal", adjustable="datalim"); mp.axis("off")
for _, r in pts.iterrows():
    sel = r.sid == SEL
    mp.plot(r.geometry.x, r.geometry.y, marker="o", ms=4.6 if sel else 3.2, mfc=KNOWN if sel else "white", mec=KNOWN,
            mew=0.8, zorder=6)
lab = {"08377900": "Rio Mora", "08378500": "Pecos nr Pecos", "08379500": "Pecos nr Anton Chico", "08380500": "Gallinas Creek",
       "08390500": "Rio Hondo", "08398500": "Rio Penasco", "08401200": "S. Seven Rivers", "08401900": "Rocky Arroyo",
       "08405150": "Dark Canyon", "08405500": "Black River", "08408500": "Delaware River"}
off = {"08377900": (-5, 4), "08378500": (-5, -1), "08379500": (-5, -2), "08380500": (5, 2), "08390500": (-5, 0), "08398500": (-5, 0),
       "08401200": (-5, 1.5), "08401900": (-5, -1.5), "08405150": (-5, 0), "08405500": (-6, -3), "08408500": (-5, -3)}
for _, r in pts.iterrows():
    dx, dy = off[r.sid]
    mp.annotate(lab[r.sid], (r.geometry.x, r.geometry.y), xytext=(dx, dy), textcoords="offset points", fontsize=5.2,
                ha="right" if dx < 0 else "left", va="center", fontweight="bold" if r.sid == SEL else None,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7))
mx, my = main.geometry.iloc[int(len(main) * 0.55)].coords[0]
mp.text(mx - 8e3, my, "Pecos\nRiver", fontsize=6.0, color="#2E6DA4", fontstyle="italic", ha="right", va="center", linespacing=1.0)
sx, sy = mp.get_xlim()[0] + 10e3, mp.get_ylim()[0] + 10e3                                       # 100 km scale bar
mp.plot([sx, sx + 100e3], [sy, sy], color=KNOWN, lw=0.8); mp.text(sx + 50e3, sy + 5e3, "100 km", fontsize=5.0, ha="center", va="bottom")
ax.text(3, H - 2.5, "Pecos River and the study gauges in it", fontsize=7.0, fontweight="bold", va="top")
ax.text(3, H - 7.0, f"{len(pts)} gauges at catchment outlets (circles); shaded, their catchments", fontsize=5.4, color="#555", va="top")

# ---------------- one gauge's record laid out along the river ----------------
q = pd.read_parquet(DATA / "pred.parquet", filters=[("gauge_id", "==", f"hysets_{SEL}")])
T0 = pd.Timestamp("1997-10-01")
q = q[(q.date >= T0) & (q.date <= T)].sort_values("date")
LO, HI = np.log10(0.01), np.log10(5.0)
hh = lambda v: (np.log10(np.clip(v, 0.01, 5.0)) - LO) / (HI - LO) * HM
uu = lambda d: ((d - T0) / (T - T0))
U = np.linspace(0, 1, 400)
band = np.r_[np.c_[at(U, 0)], np.c_[at(U[::-1], HM)]]
mp.add_patch(Polygon(band, closed=True, fc="#F4F7FB", ec="#C9D6E6", lw=0.6, zorder=1.5))
u13 = uu(pd.Timestamp("2012-10-01")); U13 = np.linspace(u13, 1, 40)
mp.add_patch(Polygon(np.r_[np.c_[at(U13, 0)], np.c_[at(U13[::-1], HM)]], closed=True, fc="#DCE7F4", ec="none", zorder=1.6))
for v in (0.1, 1.0):                                                   # flow levels, parallel to the river
    mp.plot(*at(U, hh(v)), color="#D5DEE9", lw=0.4, zorder=1.7)
    mp.text(*at(0, hh(v)), f"{v:g}", fontsize=5.0, color="#777", ha="center", va="bottom")
mp.text(*at(0, 0), "0.01", fontsize=5.0, color="#777", ha="center", va="bottom")
mp.text(*at(0, HM), "5", fontsize=5.0, color="#777", ha="center", va="bottom")
mp.plot(*at(U, hh(Q2)), color=ZONE_TXT, lw=0.7, zorder=1.8)
mp.text(*at(0.0, hh(Q2)), "flood", fontsize=5.0, color=ZONE_TXT, ha="center", va="bottom")
for y in (1998, 2003, 2008, 2013):                                     # years, across the band
    u_ = uu(pd.Timestamp(f"{y}-01-01"))
    mp.plot(*zip(at(u_, 0), at(u_, HM)), color="#D5DEE9", lw=0.4, zorder=1.7)
    mp.text(*at(u_, HM + 4e3), str(y), fontsize=5.4, color="#555", ha="left", va="center")
ua = uu(q.date).to_numpy(); hr = hh(q.q_obs.to_numpy())
# smoothed line: the centred 183-day running maximum of daily flow, then a Gaussian filter (sd 30 days) on log flow
qs = q.set_index("date").q_obs.clip(lower=0.01)
env = np.log10(qs.rolling(183, center=True, min_periods=1).max()).rolling(181, center=True, min_periods=1,
                                                                     win_type="gaussian").mean(std=30)
he = (env.to_numpy() - LO) / (HI - LO) * HM
lx, ly = at(ua, he)
mp.add_patch(Polygon(np.r_[np.c_[lx, ly], np.c_[at(ua[::-1], 0)]], closed=True, fc="#9DBDE0", ec="none", alpha=0.6, zorder=2.5))
mp.plot(lx, ly, color="#2F65A7", lw=1.0, zorder=3)
f = q.q_obs.to_numpy() > Q2
mp.scatter(*at(ua[f], hr[f]), s=6, color=ZONE_TXT, lw=0, zorder=4)
mp.plot(*zip(at(1, 0), at(1, HM)), color=KNOWN, lw=0.8, zorder=4)
xt_, yt_ = at(1, HM * 0.62)
mp.text(xt_, yt_ - 5e3, "evening t, 11 Sep 2013", fontsize=5.4, fontweight="bold", ha="center", va="top")
mp.plot(*zip((g.x, g.y), at(1, 0)), color="#8FA9C8", lw=0.7, ls=(0, (2, 1.5)), zorder=2)          # the gauge -> its record
ax.text(W - 2, 13.0, "Black River above Malaga:\nflow, Oct 1997 to t", fontsize=6.4, fontweight="bold", ha="right", va="top", linespacing=1.1)
ax.text(W - 2, 6.2, f"time runs down the river; across it, flow (mm/day, log)\nline: half-year maximum, smoothed\nred: the {int(f.sum())} days above the flood level",
        fontsize=5.2, color="#555", ha="right", va="top", linespacing=1.2)

out = HERE / "out"; out.mkdir(exist_ok=True)
fig.savefig(out / "concept_river.png", dpi=300); fig.savefig(out / "concept_river.pdf")
