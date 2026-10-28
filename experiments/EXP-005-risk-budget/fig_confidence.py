"""Draft figure (2026-10-14): the calibrated GeoCRC threshold reads as the model's confidence in each region.

Top row, maps at the main alphas (mean over the scored units):
  a flood  GeoCRC multiplier m per HydroBASINS region (alert if forecast >= m x the model's 2-year flow);
  b fire   share of small fires flagged at the GACC cut-off (the cut-off c is printed);
  c quake  GeoCRC margin per NSHM region (issue IPE + margin).
  Colour: dark = the model is trusted closer to face value (high m, few small fires flagged, small margin).
Bottom row, the threshold against how the model does on its own (descriptive, scored period; confidence_extract.py):
  d flood  m vs the share of floods the model warns at face value (m = 1);
  e fire   share of small fires flagged vs the GACC's AUC (the cut-off itself follows the regional score scale);
  f quake  margin issued to each event vs the number of earlier events in its region (deferred below 9).
Inputs: confidence_regions.csv, confidence_eq_events.csv; HydroBASINS L3; GACC boundaries; NSHM 2018 WUS polygon.
Output: out/confidence.{png,pdf} and the compact scatter-only version
confidence_scatter.{png,pdf} (drafts; not paper figures).

    python fig_confidence.py
"""
from __future__ import annotations
import importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "src"))
from regimecrc.figstyle import style, Heads, KNOWN, THR, GEO_BLUE, WIDTH_IN, REGION_COLS

DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
OUT = HERE / "out"                                       # draft, not a paper figure
TRUST = THR                                                     # light = discounted, dark = trusted near face value
TRUST_R = THR.reversed()                                        # for scales where a SMALL value means trust
NM, NF = Normalize(0.1, 1.0), Normalize(0.2, 0.7)                 # flood m, fire share flagged
CONUS = (-2.40e6, 2.30e6, 0.25e6, 3.20e6)                       # EPSG:5070 frame (drops Puerto Rico, Hawaii)
WEST_C, CEUS_C = "#2B6CB0", "#C37A29"


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.path.insert(0, str(Path(path).parent)); spec.loader.exec_module(m)
    sys.path.remove(str(Path(path).parent))
    return m


def cbar(fig, ax, norm, cmap, label, ticks=None):
    cax = ax.inset_axes([0.06, -0.06, 0.55, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks)
    cb.outline.set_linewidth(0.4); cax.tick_params(labelsize=5, length=2, width=0.4)
    cb.set_label(label, fontsize=5.4, labelpad=1.5)


def scatters(fig, H, axs, L, fl, fi, eq, E, names, y=1.16):
    """Threshold against the model's own skill: flood m, fire share flagged, quake margin vs history."""
    # (d) flood scatter
    ax = axs[0]
    ax.scatter(fl.skill, fl.threshold, s=4 + fl.n / 6, c=TRUST(NM(fl.threshold)), edgecolor=KNOWN, linewidth=0.4, zorder=3)
    rho = fl.threshold.corr(fl.skill, method="spearman")
    for reg in ("7030049270", "7030047840", "7030038340", "7030073620", "7030014930", "7030046750"):
        r = fl.loc[reg]
        off = {"7030047840": (4, -7), "7030049270": (0, 5)}.get(reg, (3, 2))
        ax.annotate(names[reg], (r.skill, r.threshold), xytext=off, textcoords="offset points", fontsize=4.8, color="#444",
                    ha="center" if reg == "7030049270" else "left")
    ax.set_xlabel("share of floods warned at face value (m = 1)", fontsize=5.6)
    ax.set_ylabel("GeoCRC m", fontsize=5.6); ax.tick_params(labelsize=5.2)
    ax.set_xlim(0.15, 0.65); ax.set_ylim(0.1, 1.0)
    H.add(ax, L[0], "Weaker forecast, lower m", sub=f"17 regions (size: basins); Spearman rho {rho:.2f}", y=y)

    # (e) fire scatter
    ax = axs[1]
    ax.scatter(fi.skill, fi.cost, s=12, c=TRUST_R(NF(fi.cost)), edgecolor=KNOWN, linewidth=0.4, zorder=3)
    for reg, r in fi.iterrows():
        off = {"ONCC": (-3, -7), "SWCC": (3, 3), "OSCC": (3, 3)}.get(reg, (3, 2))
        ax.annotate(reg, (r.skill, r.cost), xytext=off, textcoords="offset points", fontsize=4.8, color="#444",
                    ha="right" if reg == "ONCC" else "left")
    rho_c = fi.cost.corr(fi.skill, method="spearman"); rho_t = fi.threshold.corr(fi.skill, method="spearman")
    ax.set_xlabel("AUC of the model in the GACC, 2015-2024", fontsize=5.6)
    ax.set_ylabel("share of small fires flagged", fontsize=5.6); ax.tick_params(labelsize=5.2)
    H.add(ax, L[1], "Weaker model, more fires flagged",
          sub=f"9 GACCs; Spearman rho {rho_c:.2f} (cut-off itself vs AUC: {rho_t:.2f})", y=y)

    # (f) quake: margin vs history
    ax = axs[2]
    for reg, col in (("West", WEST_C), ("CEUS", CEUS_C)):
        e = E[E.region == reg]
        ok = e.lam.notna()
        ax.scatter(e.n_past[ok], e.lam[ok], s=7, color=col, edgecolor="white", linewidth=0.3, zorder=3, label=reg)
        ax.scatter(e.n_past[~ok], np.full((~ok).sum(), 0.15), s=12, marker="x", color=col, linewidth=0.8, zorder=3)
    ax.axvline(8.5, color="#888", lw=0.6, ls=(0, (2, 2)))
    ax.text(8.0, 0.36, "deferred\n(< 9 earlier)", fontsize=4.8, color="#555", ha="right", va="bottom")
    ax.set_xscale("log"); ax.set_xlim(0.8, 160); ax.set_ylim(0, 3.8)
    ax.set_xticks([1, 3, 10, 30, 100]); ax.set_xticklabels(["1", "3", "10", "30", "100"])
    ax.set_xlabel("earlier events in the region", fontsize=5.6); ax.set_ylabel("margin issued (MMI)", fontsize=5.6)
    ax.tick_params(labelsize=5.2); ax.legend(fontsize=5.2, loc="upper right", handletextpad=0.2)
    H.add(ax, L[2], "Bias plus thin history, larger margin",
          sub=f"CEUS mean residual +{eq.loc['CEUS', 'skill']:.1f} MMI, West +{eq.loc['West', 'skill']:.2f}", y=y)
    H.share(*L)


def main():
    style(); OUT.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(HERE / "confidence_regions.csv", dtype={"region": str}); E = pd.read_csv(HERE / "confidence_eq_events.csv")
    names = _mod(EXP / "EXP-003-flood-lstm" / "figure_redesign_2026-10-13" / "final" / "common.py", "flood_common").NAMES
    fl, fi, eq = (T[T.case == c].set_index("region") for c in ("flood", "fire", "quake"))

    fig = plt.figure(figsize=(WIDTH_IN, 4.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.62, wspace=0.32, left=0.07, right=0.985, top=0.9, bottom=0.08)
    H = Heads(fig)

    # (a) flood map
    ax = fig.add_subplot(gs[0, 0])
    h = pd.concat([gpd.read_file(DATA / "caravan" / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    h["region"] = h.HYBAS_ID.astype(str); h = h[h.region.isin(fl.index)].to_crs("ESRI:102008")
    h["geometry"] = h.geometry.simplify(3000); h = h.join(fl.threshold, on="region")
    nm = NM
    h.plot(ax=ax, color=TRUST(nm(h.threshold)), edgecolor="white", linewidth=0.4); ax.set_axis_off(); ax.set_aspect("equal")
    for _, r in h.iterrows():
        p = r.geometry.representative_point()
        if r.geometry.area > 3e11:
            ax.text(p.x, p.y, f"{r.threshold:.2f}", fontsize=4.6, ha="center", va="center",
                    color="white" if nm(r.threshold) > 0.55 else "#222")
    cbar(fig, ax, nm, TRUST, "m (alert at m x the model's flood level)", ticks=[0.2, 0.6, 1.0])
    H.add(ax, "a", "Flood: alert multiplier", sub="GeoCRC, alpha 0.3, 2007-2018")

    # (b) fire map
    ax = fig.add_subplot(gs[0, 1])
    g = gpd.read_file(EXP / "EXP-004-fpa-fod" / "sample" / "gacc" / "nifc_gacc_boundaries_simplified.geojson")
    g = g.rename(columns={"GACCAbbreviation": "region"}); g = g[g.region.isin(fi.index)].to_crs(5070)
    g["geometry"] = g.geometry.make_valid().buffer(0)
    g = g.dissolve("region").join(fi[["threshold", "cost"]])
    nf = NF
    g.plot(ax=ax, color=TRUST_R(nf(g.cost)), edgecolor="white", linewidth=0.4)
    ax.set_axis_off(); ax.set_aspect("equal"); ax.set_xlim(CONUS[:2]); ax.set_ylim(CONUS[2:])
    for reg, r in g.iterrows():
        p = r.geometry.representative_point()
        dark = nf(r.cost) < 0.45
        ax.text(p.x, p.y, f"{reg}\n{r.threshold:.3f}", fontsize=4.4, ha="center", va="center", linespacing=1.1,
                color="white" if dark else "#222")
    cbar(fig, ax, nf, TRUST_R, "share of small fires flagged", ticks=[0.2, 0.4, 0.6])
    H.add(ax, "b", "Wildfire: what the cut-off costs", sub="GeoCRC, alpha 0.25, 2015-2024; numbers: cut-off on the score")

    # (c) quake map
    ax = fig.add_subplot(gs[0, 2])
    R1 = _mod(EXP / "EXP-001-earthquake-ipe" / "run.py", "eq_run")
    conus = g.geometry.buffer(500).union_all().buffer(-500)
    west = gpd.GeoSeries([R1.wus_polygon("2018")], crs=4326).to_crs(5070).iloc[0]
    q = gpd.GeoDataFrame(dict(region=["West", "CEUS"]), geometry=[conus.intersection(west), conus.difference(west)], crs=5070)
    q = q.join(eq.threshold, on="region")
    ne = Normalize(0.5, 3.0)
    q.plot(ax=ax, color=TRUST_R(ne(q.threshold)), edgecolor="white", linewidth=0.6)
    ax.set_axis_off(); ax.set_aspect("equal"); ax.set_xlim(CONUS[:2]); ax.set_ylim(CONUS[2:])
    for _, r in q.iterrows():
        p = r.geometry.representative_point() if r.region == "West" else type(r.geometry.centroid)(1.0e6, 1.75e6)
        dark = ne(r.threshold) < 0.45
        ax.text(p.x, p.y, f"{r.region}\n+{r.threshold:.1f} MMI", fontsize=5.4, ha="center", va="center",
                color="white" if dark else "#222")
    cbar(fig, ax, ne, TRUST_R, "margin added to the IPE (MMI)", ticks=[1, 2, 3])
    H.add(ax, "c", "Earthquake: intensity margin", sub="GeoCRC, alpha 0.1, certified events 2007-2024")
    H.share("a", "b", "c")

    scatters(fig, H, [fig.add_subplot(gs[1, k]) for k in range(3)], "def", fl, fi, eq, E, names)

    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"confidence.{ext}", dpi=400)
    print("wrote", OUT / "confidence.png")

    # compact version: the three scatters only (the maps are panel a of each case's method figure)
    fig = plt.figure(figsize=(WIDTH_IN, 2.35))
    gs = fig.add_gridspec(1, 3, wspace=0.34, left=0.07, right=0.985, top=0.78, bottom=0.17)
    H = Heads(fig)
    scatters(fig, H, [fig.add_subplot(gs[0, k]) for k in range(3)], "abc", fl, fi, eq, E, names, y=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"confidence_scatter.{ext}", dpi=400)
    print("wrote", OUT / "confidence_scatter.png")


if __name__ == "__main__":
    main()
