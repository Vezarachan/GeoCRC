"""Figure 1 component: one national CRC, in the style of Xiayin's 'decision dilemma' panel (rounded grey frame, black arrows,
a filled tag under the chart).
Step 1: the calibration data, the 15 earlier water years (1998-2012) of all regions pooled (schematic cards). Step 2 (SCHEMATIC
curves, REAL level): floods missed against the alert level m, one grey curve per past year; black, their mean plus one imagined
year with every flood missed, (sum L + 1)/(n + 1); the highest m where it stays at or below alpha is the one national level
(m = 0.59 in water year 2013, REAL).
Right (REAL, EXP-003 at alpha = 0.3, water years 2007-2018): the share of floods missed in each HydroBASINS level-3 region under
that one level (grey at alpha, red above, blue below, values above 0.7 shown at 0.7: the scale of the flood results figure).
The national average meets alpha (25%) while regions fail (Rio Grande 63%).
Type follows the AAG graphics guidelines (text > 6 pt at final size, Arial, lines >= 0.3 pt).
Output: components/c3_global_crc.{svg,pdf,tiff,png}. Run with PYTHONPATH=../../src."""
import os
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, ConnectionPatch
from regimecrc.figstyle import DIV

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "EXP-003-flood-lstm"
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset")) / "caravan"
ALPHA, RIO = 0.3, "7030049270"
INK, FRAME, NAT, OKC, BADC = "#1A1A1A", "#9A9A9A", "#7F7F7F", "#3E4A6B", "#8E2F3B"
ALPHA_RED = "#B03A3A"
NMISS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)

ex = pd.read_csv(EXP3 / "fig_extract_example.csv")
M_NAT = float(ex.m_nat.iloc[0])
u = pd.read_csv(EXP3 / "units.csv"); u["region"] = u.region.astype(str)
x = u[(u.scheme == "Global CRC") & (u.wy >= 2007) & ((u.alpha == ALPHA) | u.alpha.isna())]
NAT_MISS, per = x.loss.mean(), x.groupby("region").loss.mean()

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
W, H = 180.0, 56.0                                                     # mm
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def arrow(p0, p1, color=INK, lw=2.4, ms=12):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=3))


def box(x0, y0, w, h, fc, ec="none", lw=1.6, r=3.0, z=1):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


box(8, 3, 168, 50, "none", ec=FRAME, lw=1.6, r=6)                     # the frame
arrow((1, 29), (12, 29))

# ---- step 1: the calibration data, the earlier water years of all regions pooled ----
N_PAST = 15                                                            # water years 1998-2012 before 2013
ax.text(25, 48, "Past floods", fontsize=10, ha="center", va="center", color=INK)
rng = np.random.default_rng(3)
for k in range(5, -1, -1):                                             # a stack of year cards, front card on top
    x0_, y0_ = 14 + k * 1.2, 18 + k * 1.6
    box(x0_, y0_, 17, 12, "white", ec=INK, lw=1.0, r=1.5, z=2 + (5 - k))
fx = np.linspace(15.5, 29.5, 60)                                       # schematic hydrograph on the front card
fy = 20.5 + 1.2 * np.exp(-((fx - 19.5) / 0.7) ** 2) * 6 + 0.9 * np.exp(-((fx - 25.5) / 1.0) ** 2) * 4
ax.plot(fx, fy, color="#4F8FC9", lw=1.0, zorder=9)
ax.text(25, 14.5, f"{N_PAST} past years,\nall regions pooled", fontsize=8.5, ha="center", va="top", color=INK, linespacing=1.1)
arrow((39, 29), (47, 29))

# ---- step 2: calibrate one level (SCHEMATIC curves, REAL m) ----
ax.text(71, 48, "Calibrate one level", fontsize=10, ha="center", va="center", color=INK)
ch = fig.add_axes([56 / W, 15.5 / H, 32 / W, 21 / H])
mm = np.linspace(0.02, 8.0, 1600)                                      # wide grid: every curve reaches 1 within the view
curves = []
for k in range(N_PAST):                                               # one curve per past year: floods missed against m
    c0, s0 = np.exp(rng.normal(np.log(M_NAT) + 0.35, 0.35)), rng.uniform(3.5, 6.0)   # 0 at low m, 1 (all missed) at high m
    curves.append(1 / (1 + np.exp(-(np.log(mm) - np.log(c0)) * s0)))
curves = np.array(curves)
bold = (curves.sum(0) + 1.0) / (N_PAST + 1)                            # their mean plus one year with every flood missed
shift = mm[np.argmax(bold > ALPHA)] / M_NAT                            # place the crossing at the real national m
xm = mm / shift
for c in curves:
    ch.plot(xm, c, color="#B5B5B5", lw=0.5)
ch.plot(xm, bold, color=INK, lw=1.8)
ch.axhline(ALPHA, color=ALPHA_RED, lw=1.0, ls=(0, (3, 2)))
ch.plot([M_NAT, M_NAT], [0, ALPHA], color=NAT, lw=1.2)
ch.scatter([M_NAT], [ALPHA], s=24, color=NAT, zorder=4)
ch.text(1.55, ALPHA - 0.02, "α", color=ALPHA_RED, fontsize=9.5, ha="right", va="top")
ch.set_xlim(0.05, 1.6); ch.set_ylim(0, 1.05)
ch.set_xticks([M_NAT]); ch.set_xticklabels([f"alert level m = {M_NAT:.2f}"], fontsize=8.5)
ch.set_yticks([]); ch.tick_params(length=3, width=1.2)
for k in ("top", "right"):
    ch.spines[k].set_visible(False)
for k in ("left", "bottom"):
    ch.spines[k].set_linewidth(1.6)
ch.set_ylabel("risk = floods missed", fontsize=8.0, labelpad=2)
ax.text(55, 43.2, "grey: risk in each past year", fontsize=7.5, color="#8A8A8A", ha="left", va="center")
ax.text(55, 39.8, "black: expected risk + margin", fontsize=7.5, color=INK, ha="left", va="center")
box(52, 3.8, 38, 5.6, NAT, r=2.2, z=2)                                   # tag, as 'Uncalibrated' in the dilemma panel
ax.text(71, 6.6, "Global CRC", fontsize=9.5, color="white", ha="center", va="center", zorder=3)
arrow((92, 29), (99, 29))

# ---- right: what the one level delivers, region by region (REAL) ----
h = pd.concat([gpd.read_file(DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
h["region"] = h.HYBAS_ID.astype(str)
study = h[h.region.isin(per.index)].to_crs("ESRI:102008").copy()
study["geometry"] = study.geometry.simplify(6000)
study["miss"] = study.region.map(per).clip(upper=0.7)
mp = fig.add_axes([100 / W, 12 / H, 40 / W, 32 / H])
study.plot(ax=mp, column="miss", cmap=DIV, norm=NMISS, edgecolor="white", linewidth=0.5)
study[study.region == RIO].boundary.plot(ax=mp, color=INK, linewidth=1.2)
mp.set_aspect("equal"); mp.axis("off")
c_ = study[study.region == RIO].geometry.iloc[0].representative_point()
ax.text(120, 48, "Floods missed, each region", fontsize=10, ha="center", va="center", color=INK)
cax = fig.add_axes([103 / W, 8.0 / H, 34 / W, 1.6 / H])                   # colour bar with alpha marked
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NMISS, cmap=DIV), cax=cax, orientation="horizontal")
cb.set_ticks([0, ALPHA, 0.7]); cb.set_ticklabels(["0", "α", "≥ 0.7"]); cb.ax.tick_params(labelsize=8, length=2, pad=1)
cb.outline.set_linewidth(0.5)

# outcomes, as text beside the map
ax.text(142, 36.5, "✓", fontsize=13, fontweight="bold", color=OKC, ha="left", va="center", family="DejaVu Sans")
ax.text(147.5, 36.5, f"Nationwide:\n{NAT_MISS:.0%} missed ≤ α", fontsize=9.0, fontweight="bold", color=OKC, ha="left",
        va="center", linespacing=1.15)
ax.text(142, 18.5, "✗", fontsize=13, fontweight="bold", color=BADC, ha="left", va="center", family="DejaVu Sans")
ax.text(147.5, 18.5, f"Rio Grande:\n{per[RIO]:.0%} missed > α", fontsize=9.0, fontweight="bold", color=BADC, ha="left",
        va="center", linespacing=1.15)
fig.canvas.draw()                                                      # map aspect is applied at draw time
rx, ry = ax.transData.inverted().transform(mp.transData.transform((c_.x, c_.y)))
top = fig.add_axes([0, 0, 1, 1], zorder=5); top.set_xlim(0, W); top.set_ylim(0, H); top.axis("off")   # above the map
top.plot([rx, 141], [ry, 18.5], color=BADC, lw=1.0)
top.plot(rx, ry, marker="o", ms=2.5, color=BADC)

out = HERE / "components"; out.mkdir(exist_ok=True)
for ext in ("svg", "pdf"):
    fig.savefig(out / f"c3_global_crc.{ext}", transparent=True)
fig.savefig(out / "c3_global_crc.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(out / "c3_global_crc.png", dpi=300, transparent=True)
print(f"m_nat {M_NAT:.2f}; nation {NAT_MISS:.3f}; Rio Grande {per[RIO]:.3f}; regions above alpha {(per > ALPHA).sum()} of {len(per)}")
