"""Figure 1 row components, matching the hand-assembled layout (GeoAI model icon -> calibration -> regional outcome; the icon,
the frame and the incoming arrows are hers). Two rows with identical geometry so they stack:
  c5_row_standard_crc: one level calibrated from all regions pooled (SCHEMATIC curves: grey, risk in each past year; black,
    expected risk + margin; REAL level m = 0.59, water year 2013) -> risk in each region under that level (REAL map).
  c6_row_geocrc: each region calibrated from its own past years (REAL curves of the Rio Grande and the Great Basin, water years
    1998-2012; REAL levels 0.21 and 0.91); a branch sends regions with fewer than B/alpha - 1 = 3 past years to deferral (hand over to the
    forecaster; schematic) and the others to the risk in each region under GeoCRC (REAL map).
Maps: share of floods missed per HydroBASINS level-3 region, EXP-003 at alpha = 0.3, water years 2007-2018 (grey at alpha, red
above, blue below, values above 0.7 shown at 0.7). Type follows the AAG graphics guidelines (text > 6 pt at final size, Arial).
Output: components/c5_row_standard_crc.*, components/c6_row_geocrc.* (svg, pdf, tiff, png). Run with PYTHONPATH=../../src."""
import os, math
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from paperfigs.figstyle import DIV, REGION_COLS

HERE = Path(__file__).resolve().parent
EXP3 = HERE.parent / "EXP-003-flood-lstm"
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
ALPHA, B, YEAR = 0.3, 1.0, 2013
NEED = math.ceil(B / ALPHA - 1)
RIO, GB = "7030049270", "7030073620"
INK, NAT, HOLD, GEO, ALPHA_RED = "#1A1A1A", "#9A9A9A", "#6B6B6B", "#1F4E99", "#B03A3A"
OKC, BADC = "#3E4A6B", "#8E2F3B"
NMISS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
                     "svg.fonttype": "none", "pdf.fonttype": 42})

u = pd.read_csv(EXP3 / "units.csv"); u["region"] = u.region.astype(str)
sel = lambda s: u[(u.scheme == s) & ((u.alpha == ALPHA) | u.alpha.isna())]
STD, GEOU = sel("Global CRC"), sel("RegimeCRC (HydroBASINS)")
M_NAT = float(pd.read_csv(EXP3 / "fig_extract_example.csv").m_nat.iloc[0])
M_REG = GEOU[GEOU.wy == YEAR].set_index("region").m
cv = pd.read_csv(EXP3 / "fig_extract_curves.csv", dtype={"region": str})
h = pd.concat([gpd.read_file(DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
h["region"] = h.HYBAS_ID.astype(str)
STUDY = h[h.region.isin(u.region.unique())].to_crs("ESRI:102008").copy()
STUDY["geometry"] = STUDY.geometry.simplify(6000)

W, H = 118.0, 46.0                                                      # mm


def style_axes(a):
    a.set_yticks([]); a.tick_params(length=3, width=1.2)
    for k in ("top", "right"):
        a.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        a.spines[k].set_linewidth(1.4)


def draw(kind):
    oy = 0.0 if kind == "standard" else 15.0                            # GeoCRC: extra band below for the deferral branch
    Hk = H + oy
    fig = plt.figure(figsize=(W / 25.4, Hk / 25.4))
    fa = lambda x0, y0, w, hh, **kw: fig.add_axes([x0 / W, (y0 + oy) / Hk, w / W, hh / Hk], **kw)   # axes in row mm
    ax = fa(0, -oy, W, Hk); ax.set_xlim(0, W); ax.set_ylim(-oy, H); ax.axis("off")
    box = lambda x0, y0, w, hh, fc, **kw: ax.add_patch(FancyBboxPatch((x0, y0), w, hh, boxstyle="round,pad=0,rounding_size=2.0",
                                                                   fc=fc, **kw))
    if kind == "standard":                                              # one level from all regions pooled (schematic curves)
        ax.text(22, 43.5, "Calibrate one level", fontsize=9.5, ha="center", va="center", color=INK)
        ax.text(5, 39.8, "grey: risk in each past year", fontsize=7.5, color="#8A8A8A", va="center")
        ax.text(5, 37.2, "black: expected risk + margin", fontsize=7.5, color=INK, va="center")
        ch = fa(8, 16, 32, 18.5); style_axes(ch)
        rng = np.random.default_rng(3); mm = np.linspace(0.02, 8.0, 1600)
        cs = np.array([1 / (1 + np.exp(-(np.log(mm) - np.log(np.exp(rng.normal(np.log(M_NAT) + 0.35, 0.35)))) * rng.uniform(3.5, 6.0)))
                       for _ in range(15)])
        bold = (cs.sum(0) + B) / (len(cs) + 1)
        xm = mm / (mm[np.argmax(bold > ALPHA)] / M_NAT)
        for c in cs:
            ch.plot(xm, c, color="#B5B5B5", lw=0.5)
        ch.plot(xm, bold, color=INK, lw=1.8)
        ch.axhline(ALPHA, color=ALPHA_RED, lw=1.0, ls=(0, (3, 2)))
        ch.plot([M_NAT, M_NAT], [0, ALPHA], color=NAT, lw=1.2); ch.scatter([M_NAT], [ALPHA], s=20, color=NAT, zorder=4)
        ch.text(1.55, ALPHA - 0.03, "α", color=ALPHA_RED, fontsize=9, ha="right", va="top")
        ch.set_xlim(0.05, 1.6); ch.set_ylim(0, 1.05)
        ch.set_xticks([M_NAT]); ch.set_xticklabels([f"alert level m = {M_NAT:.2f}"], fontsize=8)
        ch.set_ylabel("risk", fontsize=8, labelpad=1)
        box(4, 1.5, 36, 5.2, NAT, ec="none")
        ax.text(22, 4.1, "Standard CRC", fontsize=9, color="white", ha="center", va="center", zorder=3)
        per = STD[STD.wy >= 2007].groupby("region").loss.mean(); nat = STD[STD.wy >= 2007].loss.mean()
        outs = [("✓", OKC, f"Nationwide:\n{nat:.0%} missed ≤ α", None), ("✗", BADC, f"Rio Grande:\n{per[RIO]:.0%} missed > α", RIO)]
    else:                                                               # each region from its own past years (real curves)
        ax.text(22, 43.5, "Calibrate each region", fontsize=9.5, ha="center", va="center", color=INK)
        ax.text(5, 39.8, "grey: risk in each past year", fontsize=7.5, color="#8A8A8A", va="center")
        ax.text(5, 37.2, "colour: expected risk + margin", fontsize=7.5, color=INK, va="center")
        for j, (reg, name, col) in enumerate(((RIO, "Rio Grande", REGION_COLS[0]), (GB, "Great Basin", REGION_COLS[2]))):
            ch = fa(6 + j * 18, 17.5, 14.5, 13.5); style_axes(ch)
            past = cv[(cv.region == reg) & (cv.wy < YEAR)]; n = past.wy.nunique()
            for _, gg in past.groupby("wy"):
                ch.plot(gg.m, gg.loss, color="#B5B5B5", lw=0.45, drawstyle="steps-post")
            e = past.groupby("m").loss.sum().add(B).div(n + 1)
            ch.plot(e.index, e.values, color=col, lw=1.7, drawstyle="steps-post")
            ch.axhline(ALPHA, color=ALPHA_RED, lw=1.0, ls=(0, (3, 2)))
            ch.plot([M_REG[reg]] * 2, [0, ALPHA], color=col, lw=1.2); ch.scatter([M_REG[reg]], [ALPHA], s=18, color=col, zorder=4)
            ch.set_xscale("log"); ch.set_xlim(0.1, 2); ch.set_ylim(0, 1.05); ch.minorticks_off()
            ch.set_xticks([M_REG[reg]]); ch.set_xticklabels([f"m = {M_REG[reg]:.2f}"], fontsize=8)
            ch.set_title(name, fontsize=8, color=col, fontweight="bold", pad=1.5)
            if j == 0:
                ch.set_ylabel("risk", fontsize=8, labelpad=1)
        box(4, 1.5, 36, 5.2, GEO, ec="none")
        ax.text(22, 4.1, "GeoCRC", fontsize=9, color="white", ha="center", va="center", zorder=3)
        per = GEOU[GEOU.wy >= 2007].groupby("region").loss.mean()
        outs = [("✓", OKC, "Every region\nnear or below α", None), ("✓", OKC, f"Rio Grande:\n{per[RIO]:.0%} missed ≤ α", RIO)]

    ax.add_patch(FancyArrowPatch((44, 25), (52, 25), arrowstyle="-|>", mutation_scale=11, color=INK, lw=2.2, shrinkA=0, shrinkB=0))
    if kind != "standard":                                              # branch: regions with too few past years defer
        ax.text(48, 27.0, f"≥ {NEED} past\nyears", fontsize=7.5, color=INK, ha="center", va="bottom", linespacing=1.0)
        ax.add_patch(FancyArrowPatch((44, 22), (52, -7.5), arrowstyle="-|>", mutation_scale=11, color=HOLD, lw=2.2, shrinkA=0,
                                     shrinkB=0, connectionstyle="angle,angleA=-90,angleB=180,rad=4"))
        ax.text(42.5, -3.5, f"< {NEED} past\nyears", fontsize=7.5, color=HOLD, ha="right", va="center", linespacing=1.0)
        box(54, -13, 62, 11, "white", ec=HOLD, lw=1.0)
        ax.add_patch(FancyBboxPatch((57, -10.5), 9, 6, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=HOLD, lw=0.8,
                                    hatch="////", zorder=2))
        ax.text(69, -7.5, "Too little history: defer,\nhand over to the forecaster", fontsize=8.5,
                fontweight="bold", color=HOLD, ha="left", va="center", linespacing=1.15)
    st = STUDY.copy(); st["miss"] = st.region.map(per).clip(upper=0.7)
    ax.text(70, 43.5, "Floods missed in each region", fontsize=9.5, ha="center", va="center", color=INK)
    mp = fa(54, 9, 32, 31)
    st.plot(ax=mp, column="miss", cmap=DIV, norm=NMISS, edgecolor="white", linewidth=0.4)
    st[st.region == RIO].boundary.plot(ax=mp, color=INK, linewidth=1.0)
    mp.set_aspect("equal"); mp.axis("off")
    cax = fa(57, 5.0, 27, 1.5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NMISS, cmap=DIV), cax=cax, orientation="horizontal")
    cb.set_ticks([0, ALPHA, 0.7]); cb.set_ticklabels(["0", "α", "≥ 0.7"]); cb.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    fig.canvas.draw()
    top = fa(0, -oy, W, Hk, zorder=5); top.set_xlim(0, W); top.set_ylim(-oy, H); top.axis("off")
    for (sym, col, txt, reg), y in zip(outs, (31, 17)):
        top.text(88, y, sym, fontsize=11, fontweight="bold", color=col, ha="left", va="center", family="DejaVu Sans")
        top.text(92.5, y, txt, fontsize=8.5, fontweight="bold", color=col, ha="left", va="center", linespacing=1.15)
        if reg:
            c_ = st[st.region == reg].geometry.iloc[0].representative_point()
            rx, ry = top.transData.inverted().transform(mp.transData.transform((c_.x, c_.y)))
            top.plot([rx, 87], [ry, y], color=col, lw=0.9); top.plot(rx, ry, marker="o", ms=2.2, color=col)
    name = "c5_row_standard_crc" if kind == "standard" else "c6_row_geocrc"
    out = HERE / "components"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)


for k in ("standard", "geocrc"):
    draw(k)
print(f"standard {W:.0f} x {H:.0f} mm; GeoCRC {W:.0f} x {H + 15:.0f} mm")
