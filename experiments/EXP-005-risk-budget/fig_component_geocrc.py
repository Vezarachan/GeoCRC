"""Figure 1 component, panel d: GeoCRC calibrates each region on its own past years, or defers (2026-11-25 layout).
Step 1: cards, the earlier water years with floods of the Rio Grande (14), the Great Basin (12) and a new region (2).
Step 2 (REAL curves, EXP-003/fig_extract_curves.csv, water years before 2013): grey, share of floods missed in each past year
against the alert level lambda; bold, the calibration risk (sum L + 1)/(n + 1); each region takes the highest lambda where it
stays at or below alpha (0.20 and 0.84). The new region is drawn from the first two flood years of the Texas Gulf (1998, 1999):
with n = 2 the calibration risk is at least 1/3 > alpha at every lambda, so no level qualifies and the decision is deferred.
Step 3 (REAL, EXP-003 at alpha = 0.3, water years 2007-2018): share of floods missed in each HydroBASINS level-3 region under
GeoCRC, on the scale of c3_global_crc.
Output: components/c4_geocrc.{svg,pdf,tiff,png} (the whole panel) and components/c4_new_region.{svg,pdf,png} (the deferring
mini plot alone, same size as the other two). Run with PYTHONPATH=../../src; an argument sets another output folder."""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from paperfigs.figstyle import DIV, REGION_COLS

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "EXP-003-flood-lstm"
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
ALPHA, B, YEAR = 0.3, 1.0, 2013
NEW = "7030047840"                                                     # the new region's two years: Texas Gulf 1998, 1999
RIO, GB = "7030049270", "7030073620"
SHOW = [(RIO, "Rio Grande", REGION_COLS[0]), (GB, "Great Basin", REGION_COLS[2])]
INK, FRAME, OKC, HOLD = "#1A1A1A", "#9A9A9A", "#3E4A6B", "#6B6B6B"
GEO, ALPHA_RED = "#1F4E99", "#B03A3A"
NMISS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)

u = pd.read_csv(EXP3 / "units.csv"); u["region"] = u.region.astype(str)
g = u[(u.scheme == "RegimeCRC (HydroBASINS)") & ((u.alpha == ALPHA) | u.alpha.isna())]
M = g[g.wy == YEAR].set_index("region").m
x = g[g.wy >= 2007]
POOLED, per = x.loss.mean(), x.groupby("region").loss.mean()
cv = pd.read_csv(EXP3 / "fig_extract_curves.csv", dtype={"region": str})

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
W, H = 180.0, 76.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def arrow(p0, p1, color=INK, lw=2.4, ms=12):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, shrinkA=0, shrinkB=0, zorder=3))


def box(x0, y0, w, h, fc, ec="none", lw=1.6, r=3.0, z=1, **kw):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, **kw))


box(8, 3, 168, 70, "none", ec=FRAME, lw=1.6, r=6)
arrow((1, 49), (12, 49))

# ---- step 1: past floods kept apart by region (SCHEMATIC cards) ----
ax.text(26, 68, "Past floods", fontsize=10, ha="center", va="center", color=INK)
NP = {r_: cv[(cv.region == r_) & (cv.wy < YEAR)].wy.nunique() for r_ in (RIO, GB)}   # earlier years with floods
rows = [("Rio Grande", REGION_COLS[0], 4, f"{NP[RIO]} years"), ("Great Basin", REGION_COLS[2], 4, f"{NP[GB]} years"),
        ("new region", HOLD, 1, "2 years")]
for i, (name, col, k_, lab) in enumerate(rows):
    y0 = (54, 42.5, 21.2)[i]
    for k in range(k_, -1, -1):
        box(12.5 + k * 0.8, y0 + k * 0.7, 8, 6, "white", ec=col, lw=1.0, r=1.0, z=2 + (k_ - k))
    ax.text(25.5, y0 + 5.0, name, fontsize=8.0, color=col if col != HOLD else INK, fontweight="bold", ha="left", va="center")
    ax.text(25.5, y0 + 1.6, lab, fontsize=7.5, color=INK, ha="left", va="center")
arrow((42.3, 49), (47.5, 49)); arrow((42.3, 24.5), (47.5, 24.5), color=HOLD)

# ---- step 2: calibrate each region from its own past years (REAL curves and levels) ----
ax.text(72, 68, "Calibrate each region", fontsize=10, ha="center", va="center", color=INK)
def mini(f, rect, reg, name, col, years, lam, ylabel=False):
    """One region's calibration: thin, past years; bold, calibration risk; lam None = no level qualifies."""
    ch = f.add_axes(rect)
    past = cv[(cv.region == reg) & cv.wy.isin(years)]; n = past.wy.nunique()
    for _, gg in past.groupby("wy"):
        gg = gg.sort_values("m"); ch.plot(gg.m, gg.loss, color="#B5B5B5", lw=0.5, drawstyle="steps-post")
    exp_ = past.groupby("m").loss.sum().add(B).div(n + 1)
    ch.plot(exp_.index, exp_.values, color=col, lw=1.8, drawstyle="steps-post")
    ch.axhline(ALPHA, color=ALPHA_RED, lw=1.0, ls=(0, (3, 2)))
    ch.set_xscale("log"); ch.set_xlim(0.1, 2); ch.set_ylim(0, 1.05); ch.minorticks_off()
    if lam is None:
        assert exp_.min() > ALPHA
        ch.set_xticks([]); ch.set_xlabel("no λ", fontsize=8.0, labelpad=4.5)
    else:
        ch.plot([lam, lam], [0, ALPHA], color=col, lw=1.2); ch.scatter([lam], [ALPHA], s=20, color=col, zorder=4)
        ch.set_xticks([lam]); ch.set_xticklabels([f"λ = {lam:.2f}"], fontsize=8.0)
    ch.set_yticks([]); ch.tick_params(length=3, width=1.2, which="major")
    for k in ("top", "right"):
        ch.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        ch.spines[k].set_linewidth(1.4)
    ch.set_title(name, fontsize=8.0, color=col if lam is not None else INK, fontweight="bold", pad=2)
    if ylabel:
        ch.set_ylabel("share of\nfloods missed", fontsize=7.0, labelpad=3, linespacing=1.1)


before = lambda reg: sorted(cv[(cv.region == reg) & (cv.wy < YEAR)].wy.unique())
for j, (reg, name, col) in enumerate(SHOW):
    mini(fig, [(54 + j * 20) / W, 43.5 / H, 16 / W, 15.5 / H], reg, name, col, before(reg), M[reg], ylabel=j == 0)
NEWY = before(NEW)[:2]
mini(fig, [54 / W, 17 / H, 16 / W, 15.5 / H], NEW, "new region", HOLD, NEWY, None, ylabel=True)
box(53, 4.6, 37, 5.6, GEO, r=2.2, z=2)                                   # tag
ax.text(71.5, 7.4, "GeoCRC", fontsize=9.5, color="white", ha="center", va="center", zorder=3)
arrow((93, 49), (100, 49), color=OKC); ax.text(96, 51.5, "Act", fontsize=8.5, color=OKC, ha="center", va="bottom")
arrow((73, 24.5), (104, 24.5), color=HOLD)
ax.text(88, 25.8, "Too little history", fontsize=8.5, color=HOLD, ha="center", va="bottom")
box(104.5, 19.5, 62, 10, "#E5E5E5", r=1.6, z=2)
ax.text(135.5, 24.5, "Defer & hand over to specialist", fontsize=9.0, fontweight="bold", color="#4D4D4D", ha="center", va="center", zorder=3)

# ---- step 3: risk in each region under GeoCRC (REAL) ----
h = pd.concat([gpd.read_file(DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
h["region"] = h.HYBAS_ID.astype(str)
study = h[h.region.isin(per.index)].to_crs("ESRI:102008").copy()
study["geometry"] = study.geometry.simplify(6000)
study["miss"] = study.region.map(per).clip(upper=0.7)
mp = fig.add_axes([102 / W, 38.5 / H, 38 / W, 28 / H])
study.plot(ax=mp, column="miss", cmap=DIV, norm=NMISS, edgecolor="white", linewidth=0.5)
study[study.region == RIO].boundary.plot(ax=mp, color=INK, linewidth=1.2)
mp.set_aspect("equal"); mp.axis("off")
c_ = study[study.region == RIO].geometry.iloc[0].representative_point()
ax.text(121, 68, "Floods missed in each region", fontsize=10, ha="center", va="center", color=INK)
cax = fig.add_axes([104 / W, 36.0 / H, 34 / W, 1.6 / H])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NMISS, cmap=DIV), cax=cax, orientation="horizontal")
cb.set_ticks([0, ALPHA, 0.7]); cb.set_ticklabels(["0", "α", "≥ 0.7"]); cb.ax.tick_params(labelsize=8, length=2, pad=1)
cb.outline.set_linewidth(0.5)

ax.text(142, 60, "✓", fontsize=13, fontweight="bold", color=OKC, ha="left", va="center", family="DejaVu Sans")
ax.text(147.5, 60, f"Every region\nnear or below α", fontsize=9.0, fontweight="bold", color=OKC, ha="left", va="center",
        linespacing=1.15)
ax.text(142, 47, "✓", fontsize=13, fontweight="bold", color=OKC, ha="left", va="center", family="DejaVu Sans")
ax.text(147.5, 47, f"Rio Grande:\n{per[RIO]:.0%} missed ≤ α", fontsize=9.0, fontweight="bold", color=OKC, ha="left",
        va="center", linespacing=1.15)
fig.canvas.draw()
rx, ry = ax.transData.inverted().transform(mp.transData.transform((c_.x, c_.y)))
top = fig.add_axes([0, 0, 1, 1], zorder=5); top.set_xlim(0, W); top.set_ylim(0, H); top.axis("off")
top.plot([rx, 141], [ry, 47], color=OKC, lw=1.0)
top.plot(rx, ry, marker="o", ms=2.5, color=OKC)

out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "components"; out.mkdir(exist_ok=True)
for ext in ("svg", "pdf"):
    fig.savefig(out / f"c4_geocrc.{ext}", transparent=True)
fig.savefig(out / "c4_geocrc.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(out / "c4_geocrc.png", dpi=300, transparent=True)
print(f"m {M[RIO]:.2f}/{M[GB]:.2f}; pooled {POOLED:.3f}; Rio {per[RIO]:.3f}; max region {per.max():.3f}; above alpha {(per > ALPHA).sum()}")
f2 = plt.figure(figsize=(24 / 25.4, 24 / 25.4))                          # the deferring mini plot alone
mini(f2, [6 / 24, 5.5 / 24, 16 / 24, 15.5 / 24], NEW, "new region", HOLD, NEWY, None, ylabel=True)
for ext in ("svg", "pdf", "png"):
    f2.savefig(out / f"c4_new_region.{ext}", dpi=300, transparent=True)
print("new region:", NEWY, "earlier years with floods:", NP)
