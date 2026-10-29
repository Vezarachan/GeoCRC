"""Figure 1 row components for the other two cases under GeoCRC, same geometry as components/c6_row_geocrc (assembled by hand
them under the flood rows; the GeoAI icon, frame and incoming arrow are hers). All curves, levels and maps are REAL.
  c7_row_fire_geocrc (EXP-004, XGBoost large-fire classifier, alpha = 0.25): each GACC's cut-off from its own past years
    (fig_extract_curves.csv, 2002-2017, for 2018): Northern California 0.013 and Rocky Mountain 0.047; share of large fires not
    flagged per GACC, 2015-2024. No GACC had fewer than B/alpha - 1 = 3 past years in the scored years, so no deferral branch.
  c8_row_eq_geocrc (EXP-001, California IPE used nationwide, alpha = 0.1): each NSHM region's margin from its own past events
    at the time of the 2016 Pawnee event; share of felt-report places above the issued intensity per region, 2007-2024;
    deferral branch: CEUS events with fewer than B/alpha - 1 = 9 earlier CEUS events (4 events, REAL) defer.
Type follows the AAG graphics guidelines (text > 6 pt at final size, Arial). Run with PYTHONPATH=../../src."""
import os, sys, math
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from paperfigs.figstyle import DIV, REGION_COLS

HERE = Path(__file__).resolve().parent
E1, E4 = HERE.parent / "EXP-001-earthquake-ipe", HERE.parent / "EXP-004-fpa-fod"
INK, HOLD, GEO, ALPHA_RED, OKC = "#1A1A1A", "#6B6B6B", "#1F4E99", "#B03A3A", "#3E4A6B"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.5,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
W, H = 118.0, 46.0


def style_axes(a):
    a.set_yticks([]); a.tick_params(length=3, width=1.2)
    for k in ("top", "right"):
        a.spines[k].set_visible(False)
    for k in ("left", "bottom"):
        a.spines[k].set_linewidth(1.4)


def draw_row(name, title, curves, xscale, xlim, alpha, regions, per, map_title, outs, branch=None, legend2="Colour: expected risk + margin",
             xlabel=""):
    """curves: list of (label, colour, list of (x, loss) per past unit, chosen level); regions: GeoDataFrame with 'region'."""
    oy = 15.0 if branch else 0.0
    Hk = H + oy
    fig = plt.figure(figsize=(W / 25.4, Hk / 25.4))
    fa = lambda x0, y0, w, hh, **kw: fig.add_axes([x0 / W, (y0 + oy) / Hk, w / W, hh / Hk], **kw)
    ax = fa(0, -oy, W, Hk); ax.set_xlim(0, W); ax.set_ylim(-oy, H); ax.axis("off")
    box = lambda x0, y0, w, hh, fc, **kw: ax.add_patch(FancyBboxPatch((x0, y0), w, hh, boxstyle="round,pad=0,rounding_size=2.0",
                                                                   fc=fc, **kw))
    ax.text(22, 43.5, title, fontsize=9.5, ha="center", va="center", color=INK)
    ax.text(5, 39.8, "Grey: risk in each past year" if "fire" in name else "Grey: risk in each past event", fontsize=7.5,
            color="#8A8A8A", va="center")
    ax.text(5, 37.2, legend2, fontsize=7.5, color=INK, va="center")
    for j, (lab, col, past, lev) in enumerate(curves):
        ch = fa(6 + j * 18, 17.5, 14.5, 13.5); style_axes(ch)
        n = len(past)
        for x_, l_ in past:
            ch.plot(x_, l_, color="#B5B5B5", lw=0.45, drawstyle="steps-post")
        xg = past[0][0]
        e = (np.sum([l_ for _, l_ in past], axis=0) + 1.0) / (n + 1)
        ch.plot(xg, e, color=col, lw=1.7, drawstyle="steps-post")
        ch.axhline(alpha, color=ALPHA_RED, lw=1.0, ls=(0, (3, 2)))
        ch.plot([lev, lev], [0, alpha], color=col, lw=1.2); ch.scatter([lev], [alpha], s=18, color=col, zorder=4)
        ch.set_xscale(xscale); ch.set_xlim(*xlim); ch.set_ylim(0, 1.05); ch.minorticks_off()
        ch.set_xticks([lev]); ch.set_xticklabels([f"{lev:.3g}" if lev < 0.1 else f"{lev:.2f}"], fontsize=8)
        ch.set_title(lab, fontsize=8, color=col, fontweight="bold", pad=1.5)
        ch.set_xlabel(xlabel, fontsize=7.5, labelpad=0)
        if j == 0:
            ch.set_ylabel("risk", fontsize=8, labelpad=1)
    box(4, 1.5, 36, 5.2, GEO, ec="none")
    ax.text(22, 4.1, "GeoCRC", fontsize=9, color="white", ha="center", va="center", zorder=3)
    ax.add_patch(FancyArrowPatch((44, 25), (52, 25), arrowstyle="-|>", mutation_scale=11, color=INK, lw=2.2, shrinkA=0, shrinkB=0))
    if branch:
        need, text = branch
        ax.text(48, 27.0, f"≥ {need} past\nevents", fontsize=7.5, color=INK, ha="center", va="bottom", linespacing=1.0)
        ax.add_patch(FancyArrowPatch((44, 22), (52, -7.5), arrowstyle="-|>", mutation_scale=11, color=HOLD, lw=2.2, shrinkA=0,
                                     shrinkB=0, connectionstyle="angle,angleA=-90,angleB=180,rad=4"))
        ax.text(42.5, -3.5, f"< {need} past\nevents", fontsize=7.5, color=HOLD, ha="right", va="center", linespacing=1.0)
        box(54, -13, 62, 11, "white", ec=HOLD, lw=1.0)
        ax.add_patch(FancyBboxPatch((57, -10.5), 9, 6, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=HOLD, lw=0.8,
                                    hatch="////", zorder=2))
        ax.text(69, -7.5, text, fontsize=8.5, fontweight="bold", color=HOLD, ha="left", va="center", linespacing=1.15)
    norm = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=alpha, vmax=0.7)
    st = regions.copy(); st["miss"] = st.region.map(per).clip(upper=0.7)
    ax.text(70, 43.5, map_title, fontsize=9.5, ha="center", va="center", color=INK)
    mp = fa(54, 9, 32, 31)
    st.plot(ax=mp, column="miss", cmap=DIV, norm=norm, edgecolor="white", linewidth=0.5)
    mp.set_aspect("equal"); mp.axis("off")
    cax = fa(57, 5.0, 27, 1.5)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax, orientation="horizontal")
    cb.set_ticks([0, alpha, 0.7]); cb.set_ticklabels(["0", "α", "≥ 0.7"]); cb.ax.tick_params(labelsize=7.5, length=2, pad=1)
    cb.outline.set_linewidth(0.5)
    fig.canvas.draw()
    top = fa(0, -oy, W, Hk, zorder=5); top.set_xlim(0, W); top.set_ylim(-oy, H); top.axis("off")
    for (txt, reg), y in zip(outs, (31, 17)):
        top.text(88, y, "✓", fontsize=11, fontweight="bold", color=OKC, ha="left", va="center", family="DejaVu Sans")
        top.text(92.5, y, txt, fontsize=8.5, fontweight="bold", color=OKC, ha="left", va="center", linespacing=1.15)
        if reg:
            sel = st[st.region == reg]
            sel.boundary.plot(ax=mp, color=INK, linewidth=1.0)
            c_ = sel.geometry.iloc[0].representative_point()
            rx, ry = top.transData.inverted().transform(mp.transData.transform((c_.x, c_.y)))
            top.plot([rx, 87], [ry, y], color=OKC, lw=0.9); top.plot(rx, ry, marker="o", ms=2.2, color=OKC)
    out = HERE / "components"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)
    print(name, f"{W:.0f} x {Hk:.0f} mm")


# ---------------- wildfire (EXP-004) ----------------
sys.path.insert(0, str(E4 / "figure_redesign"))
import fire_common as FC
FA, FYEAR = FC.ALPHA, 2018
fu = pd.read_csv(E4 / "units.csv"); fu = fu[np.isclose(fu.alpha, FA)]
pg = fu[(fu.scheme == "RegimeCRC (GACC)") & (fu.FIRE_YEAR == FYEAR)].set_index("gacc").lam.rsub(1)
fcv = pd.read_csv(E4 / "figure_redesign" / "fig_extract_curves.csv")
fcurves = []
for k, col in (("ONCC", REGION_COLS[0]), ("RMCC", REGION_COLS[2])):
    past = fcv[(fcv.unit == k) & (fcv.year < FYEAR)]
    grid = np.sort(past.pstar.unique())
    lst = [(grid, np.interp(grid, g_.pstar.to_numpy()[np.argsort(g_.pstar.to_numpy())], g_.loss.to_numpy()[np.argsort(g_.pstar.to_numpy())]))
           for _, g_ in past.groupby("year")]
    fcurves.append(({"ONCC": "N. California", "RMCC": "Rocky Mtn"}[k], col, lst, float(pg[k])))
fsc = FC.units(); fper = fsc[fsc.scheme == "RegimeCRC (GACC)"].groupby("gacc").loss.mean()
freg = FC.gaccs().rename(columns={"gacc": "region"})
draw_row("c7_row_fire_geocrc", "Calibrate each area", fcurves, "log", (2e-3, 0.3), FA, freg, fper, "Large fires missed in each area",
         [("Every area ≤ α", None), (f"N. California:\n{fper['ONCC']:.0%} missed ≤ α", "ONCC")], xlabel="cut-off")

# ---------------- earthquake (EXP-001) ----------------
sys.path.insert(0, str(E1)); sys.path.insert(0, str(E1 / "figure_redesign"))
import eq_common as EC
import figures as F
EA = EC.ALPHA; NEED = math.ceil(1 / EA - 1 - 1e-12)
b, A, U = F.load(); ev, C = F.event_curves(b)
t0 = ev.time["us10006jxs"]                                              # the 2016 Pawnee event, as in the method figure
pastm = (ev.time < t0).to_numpy()
ecurves = []
for reg in ("West", "CEUS"):
    Cs = C[pastm & (ev.region == reg).to_numpy()]
    infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
    lam = float(EC.R.GRID[np.argmax(infl <= EA)])
    ecurves.append((f"{reg}", EC.REGC[reg], [(EC.R.GRID, c) for c in Cs], lam))
eu = pd.read_csv(E1 / "units.csv"); eu = eu[np.isclose(eu.alpha.fillna(-1), EA) & (eu.scheme == "RegimeCRC (NSHM)")]
eper = eu.groupby("region").loss.mean(); ndef = int(eu.lam.isna().sum())
from shapely.geometry import Polygon as SP, MultiPolygon as SMP
ereg = EC.regions()
ereg["geometry"] = [SMP([SP(q.exterior) for q in getattr(g_, "geoms", [g_]) if q.area > 2e9]) for g_ in ereg.geometry]   # drop slivers and holes
draw_row("c8_row_eq_geocrc", "Calibrate each region", ecurves, "linear", (0, 4), EA, ereg, eper,
         "Places above issued intensity", [(f"West:\n{eper['West']:.0%} above ≤ α", "West"), (f"CEUS:\n{eper['CEUS']:.0%} above ≤ α", "CEUS")],
         branch=(NEED, f"{ndef} early CEUS events: defer,\nwait for felt reports"), xlabel="margin λ")
