"""EXP-001 figure C4: GeoRegime spatial regimes of IPE error and what they do to the decision.

a  GeoRegime regimes learned on mainshocks before 2016 (100 km cells with >= 10 DYFI boxes), with the number of regimes
   chosen by 5-fold event cross-validation, the expert WUS/CEUS boundary (USGS NSHM 1996-2018), and 2016+ places outside the learned map;
b  cross-validated error against the number of regimes and the chosen p;
c  realised loss and deferral by region on 2016-2024 for national, expert and GeoRegime (as if no expert partition existed).
Inputs: run.py outputs (georegime_cells.csv, p_selection_*.csv, summary.csv). Output: figures/eq_C4_regimes (svg/pdf/png).
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import cartopy.crs as ccrs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from regimecrc import grid_cells, assign_nearest, OUTSIDE
from regimecrc import plotting as M
import run as R

FIG = ROOT / "figures"
REG_COLS = ["#2171B5", "#D94801", "#41AB5D", "#7F2704", "#6BAED6", "#FDAE6B"]   # by mean IPE error, smallest first


def main():
    b = R.load(); c = grid_cells(b.x, b.y, R.CELL_M); b["cx"], b["cy"] = c[:, 0], c[:, 1]
    cells = pd.read_csv(HERE / "georegime_cells.csv")                      # flat GeoRegime regimes, p chosen by CV
    b["g"] = assign_nearest(cells, b.cx.to_numpy(), b.cy.to_numpy(), max_dist=R.MAP_DIST)
    learn = b[b.time < R.LEARN_UNTIL].merge(cells, on=["cx", "cy"])
    st = learn.groupby("region").agg(r=("r", "mean"), events=("event", "nunique"))
    order = st.r.sort_values().index.tolist()
    col = {g: REG_COLS[k % len(REG_COLS)] for k, g in enumerate(order)}

    fig = plt.figure(figsize=(M.DOUBLE, 3.9))
    ax = fig.add_axes([0.0, 0.04, 0.60, 0.90], projection=M.CONUS)
    M.basemap(ax, M.CONUS_EXT, scale="50m"); M.graticule(ax, 10, 5, size=5, ylim=(24, 47.5))
    for _, row in cells.iterrows():
        ax.add_patch(Rectangle((row.cx * R.CELL_M, row.cy * R.CELL_M), R.CELL_M, R.CELL_M, transform=M.CONUS,
                               facecolor=col[row.region], edgecolor="white", linewidth=0.25, alpha=0.9, zorder=2))
    out = b[(b.time >= R.LEARN_UNTIL) & (b.g == OUTSIDE)]
    ax.scatter(out.x, out.y, s=0.6, color="#4D4D4D", linewidths=0, transform=M.CONUS, zorder=3, rasterized=True)
    line = np.array(json.load(open(R.AUX / "nshm2014-2018_wus-ceus-boundary.geojson"))["geometry"]["coordinates"])
    ax.plot(line[:, 0], line[:, 1], transform=ccrs.Geodetic(), color="#272727", lw=0.8, ls=(0, (4, 2)), zorder=4)
    ax.text(-104.3, 48.6, "Expert WUS/CEUS boundary\n(USGS NSHM 1996-2018)", transform=ccrs.PlateCarree(), fontsize=5.5, va="top", zorder=5)
    handles = [Rectangle((0, 0), 1, 1, facecolor=col[g], edgecolor="none") for g in order]
    labels = [f"Regime {k + 1}: mean CDI − IPE {st.r[g]:+.2f} ({st.events[g]} events)" for k, g in enumerate(order)]
    handles.append(Line2D([], [], marker="o", ls="none", ms=2, color="#4D4D4D"))
    labels.append("2016–2024 boxes outside the learned map")
    ax.legend(handles, labels, loc="lower left", fontsize=5.2, frameon=True, framealpha=0.9, edgecolor="none",
              title=f"GeoRegime regimes, p = {len(order)} chosen by 5-fold event CV", title_fontsize=5.5, bbox_to_anchor=(0.0, 0.0))
    M.scale_bar(ax, km=500, loc=(0.62, 0.06)); M.north_arrow(ax, loc=(0.95, 0.88))
    M.crs_note(ax, "Albers equal-area conic, CONUS (EPSG 5070); 100 km cells")
    M.mtitle(ax, "Data-driven regimes of IPE error, learned on 2000–2015 mainshocks"); M.label(ax, "a")

    # b: how p is chosen: cross-validated error against the number of regimes
    axb = fig.add_axes([0.68, 0.60, 0.30, 0.33])
    cvs = [("CONUS", pd.read_csv(HERE / "p_selection_flat.csv"), "#272727")]
    for lab, t, c_ in cvs:
        t = t.reset_index(drop=True)
        best = t.cv_mse.idxmin(); sel = int(t.p[t.cv_mse <= t.cv_mse[best] + t.se[best]].min())
        axb.errorbar(t.p, t.cv_mse, yerr=t.se, color=c_, lw=0.9, ms=2.5, marker="o", capsize=1.5, elinewidth=0.5, label=f"{lab} (p = {sel})")
        axb.plot([sel], [t.cv_mse[t.p == sel].iloc[0]], marker="o", ms=6, mfc="none", mec=c_, mew=1.0)
    axb.set_xlabel("Number of regimes p"); axb.set_ylabel("CV mean squared error of CDI − IPE")
    axb.legend(fontsize=5.3, loc="upper left", frameon=False)
    axb.set_title("p chosen by event CV, one-standard-error rule", fontsize=6.8, loc="left", pad=3); M.label(axb, "b", x=-0.2)

    # c: loss and deferral on 2016-2024
    axc = fig.add_axes([0.68, 0.10, 0.30, 0.33])
    S = pd.read_csv(HERE / "summary.csv"); S = S[S.design.str.startswith("B")]
    schemes = [("national", "National"), ("expert West/CEUS", "Expert"), ("GeoRegime regimes (strict)", "GeoRegime\n(no expert)"),
]
    for j, (region, off, colr) in enumerate((("West", -0.18, M.C["regime"]), ("CEUS", 0.18, "#C47B2B"))):
        for i, (s, _) in enumerate(schemes):
            r = S[(S.scheme == s) & (S.audit == region)].iloc[0]
            if np.isfinite(r.mean_loss):
                axc.bar(i + off, r.mean_loss, width=0.34, color=colr, label=region if i == 0 else None)
                axc.plot([i + off] * 2, [r.ci_lo, r.ci_hi], color="#272727", lw=0.6)
            axc.text(i + off, (r.ci_hi if np.isfinite(r.ci_hi) else 0) + 0.008, f"{int(r.deferred)}/{int(r.units)}", ha="center", fontsize=4.6, va="bottom")
    axc.axhline(R.ALPHA, color=M.C["alpha"], lw=0.7, ls="--"); axc.text(-0.45, R.ALPHA + 0.006, "α = 0.1", color=M.C["alpha"], fontsize=5.5)
    axc.set_xticks(range(len(schemes))); axc.set_xticklabels([n for _, n in schemes], fontsize=5.3)
    axc.set_ylim(0, max(0.32, S.ci_hi.max() + 0.06)); axc.set_ylabel("Mean event loss, 2016–2024")
    axc.legend(fontsize=5.3, frameon=False, loc="upper left")
    axc.set_title("Mean loss (95% CI); numbers = deferred/units", fontsize=6.8, loc="left", pad=3); M.label(axc, "c", x=-0.2)
    M.save_pub(fig, FIG, "eq_C4_regimes")


if __name__ == "__main__":
    main()
