"""EXP-004 figures for RegimeCRC (GACC regions), in the layout of the earthquake figures.

R1 (2026-10-11): main-text alpha 0.25 (Xiayin); R1 scheme names; CRC with infeasible='conservative'; F1 and F2 show
RegimeCRC only; F3 adds the GACC plug-in and a pooled row (FG7); text >= 5 pt (FG11); the 'low cut-off' example is a large
fire flagged by its GACC cut-off that the highest GACC cut-off of the year, and also the national one, would have missed (FG12).
F1  a  GACCs coloured by their p* in YEAR, the three GACCs of b outlined (lowest, median, highest p*), large fires of YEAR;
    b  calibration for YEAR: share of large fires not flagged against p* for earlier GACC-years (thin) and the corrected
       curves (bold); each GACC takes the largest p* whose corrected miss rate is <= alpha;
    c  one GACC-year (CASE_G, YEAR) as a decision x outcome table: fires by discovery date and predicted probability, the
       cut-off, and the counts of large / small fires flagged / not flagged;
    d  risk budget: share of large fires not flagged against share of small fires flagged for each alpha.
    Explanations in CAPTIONS.md (figure review 2026-10-12; pick_examples is no longer used by F1).
F2  a  mean miss rate per GACC, 2015-2024;
    b  histogram of GACC-year miss rates (dashed line = alpha);
    c  cost: share of small fires flagged per GACC;
    d  cut-offs chosen each year from earlier years only.
F3  Global CRC (one national cut-off) vs RegimeCRC (one cut-off per GACC): a-b mean miss rate per GACC, 2015-2024, under
    each rule (same colour scale); c mean miss rate by GACC with 95% intervals; d every year in the GACC where the global
    rule fails most; e cost (share of small fires flagged). `python figures.py compare` draws F3 only (no model refit).
Inputs: fod_features.parquet (build.py), the frozen XGBoost model refitted by run.fit_predict (deterministic), and
units.csv / summary.csv (run.py). Outputs: figures/fire_F1_procedure, figures/fire_F2_risk, figures/fire_F3_compare.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory as blended
import cartopy.crs as ccrs
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from regimecrc import plotting as M
import run as R

FIG = ROOT / "figures"
YEAR = 2021
A = 0.25                                                      # main-text alpha (C6, Xiayin 2026-10-11)
RG, GL, PL = "RegimeCRC (GACC)", "Global CRC", "GACC plug-in"
# F1 b / F2: the GACCs with the lowest, median and highest RegimeCRC p* in 2021 at alpha 0.25; validated slots
SHOW = {"EACC": "#C47B2B", "SACC": "#6D19A6", "GBCC": "#19A67B"}
GNAME = {"EACC": "Eastern Area", "GBCC": "Great Basin", "NRCC": "Northern Rockies", "NWCC": "Northwest", "ONCC": "Northern California",
         "OSCC": "Southern California", "RMCC": "Rocky Mountain", "SACC": "Southern Area", "SWCC": "Southwest"}
SCEN = {"hit": ("Large fire, flagged at discovery", "#1B7837"), "miss": ("Large fire, not flagged (miss)", "#B2182B"),
        "low": ("Large fire flagged by a low GACC cut-off", "#7B4F9E"), "cost": ("Small fire, flagged (cost)", "#E08214"),
        "quiet": ("Small fire, not flagged", "#767676"), "defer": ("Too few past years: deferred", "#8C6D31")}
PICK_ORDER = ("low", "defer", "miss", "hit", "cost", "quiet")          # most constrained first; one GACC per outcome
PALE = ["#E3DCCB", "#CFD9E6", "#D9E4D2", "#EAD5D0"]
LABEL_AT = {"NWCC": (-119.4, 47.0), "ONCC": (-122.6, 40.6), "OSCC": (-117.0, 34.4), "GBCC": (-116.0, 41.3), "NRCC": (-108.5, 47.4),
            "RMCC": (-102.0, 41.0), "SWCC": (-108.5, 33.0), "SACC": (-88.0, 32.0), "EACC": (-86.0, 42.5)}
COL = {"thin": "#9DB4CF", "flagged": "#B9B9B9", "missed": "#B2182B", "bar": "#2F6DB0", "cost": "#8C8C8C"}
ORDER = ["NWCC", "ONCC", "OSCC", "GBCC", "NRCC", "RMCC", "SWCC", "SACC", "EACC"]


def gacc_shapes():
    g = json.load(open(R.DATA / "gacc" / "nifc_gacc_boundaries.geojson"))
    return {ft["properties"]["GACCAbbreviation"]: shape(ft["geometry"]) for ft in g["features"]
            if ft["properties"]["GACCAbbreviation"] != "AICC"}


def conus_axes(fig, spec, shapes, title, letter):
    ax = fig.add_subplot(spec, projection=M.CONUS)
    M.basemap(ax, M.CONUS_EXT, scale="50m"); M.graticule(ax, 10, 5, size=4.6, ylim=(24, 47.5))
    ax.add_geometries(list(shapes.values()), crs=ccrs.PlateCarree(), facecolor="none", edgecolor="#272727", linewidth=0.5, zorder=3)
    M.mtitle(ax, title); M.label(ax, letter); M.crs_note(ax, "Albers equal-area conic (EPSG 5070); lines: NIFC GACCs")
    return ax


def cutoffs(f):
    """GACC cut-off p* = 1 - lambda for every GACC-year from 2002 (NaN = deferred) and the number of earlier GACC-years;
    and the national (Global CRC) cut-off of every year."""
    su, SC, _ = R.unit_curves(f, ["gacc", "FIRE_YEAR"])
    cn, CN, _ = R.unit_curves(f, ["FIRE_YEAR"])
    rows = []
    for i in np.where(su.FIRE_YEAR >= R.CALIB_FROM)[0]:
        g, y = su.gacc[i], su.FIRE_YEAR[i]
        past = ((su.FIRE_YEAR >= R.CALIB_FROM) & (su.FIRE_YEAR < y) & (su.gacc == g)).to_numpy()
        lam = R.crc_threshold(SC[past], R.GRID, A, infeasible="conservative")
        rows.append((g, y, 1 - lam if np.isfinite(lam) else np.nan, int(past.sum())))
    nat = {}
    for y in cn.FIRE_YEAR[cn.FIRE_YEAR >= R.CALIB_FROM]:
        lam = R.crc_threshold(CN[((cn.FIRE_YEAR >= R.CALIB_FROM) & (cn.FIRE_YEAR < y)).to_numpy()], R.GRID, A, infeasible="conservative")
        nat[y] = 1 - lam if np.isfinite(lam) else np.nan
    return pd.DataFrame(rows, columns=["gacc", "FIRE_YEAR", "pstar", "n_past"]).set_index(["gacc", "FIRE_YEAR"]), pd.Series(nat)


def pick_examples(f, cut, natc):
    """One fire per outcome, each from a different GACC. Scored years 2015-2024 (deferral: the cold start, years whose GACC
    has too few earlier years); weather known. Scores favour clear cases: large fires by final size, with the predicted
    probability well away from the cut-off; small fires (< 1 ac) by distance from the cut-off; the 'low cut-off' case is a
    large fire flagged by its GACC cut-off whose p is below the highest GACC cut-off of that year and below the national
    cut-off (so a single cut-off would have missed it; FG12)."""
    d = f[f.erc.notna() & (f.FIRE_YEAR >= R.CALIB_FROM)].join(cut, on=["gacc", "FIRE_YEAR"])
    d = d[d.gacc.isin(GNAME)]
    big, top = d[R.TARGET], d.groupby("FIRE_YEAR").pstar.transform("max")
    lr = np.log10(d.p / d.pstar); ls = np.log10(d.FIRE_SIZE.clip(lower=0.1)); sc = d.FIRE_YEAR >= R.SCORE_FROM
    C = {"hit": d[sc & big & (lr >= 0)].assign(score=ls + lr.clip(upper=1)),
         "miss": d[sc & big & (lr < 0)].assign(score=ls - lr.clip(lower=-1)),
         "low": d[sc & big & (lr >= 0) & (d.p < top) & (d.p < d.FIRE_YEAR.map(natc))].assign(score=ls + np.log10(top / d.p).clip(upper=1)),
         "cost": d[sc & ~big & (lr >= 0) & (d.FIRE_SIZE < 1)].assign(score=lr.clip(upper=1.5)),
         "quiet": d[sc & ~big & (lr < 0) & (d.FIRE_SIZE < 1)].assign(score=(-lr).clip(upper=1.0)),
         "defer": d[big & d.pstar.isna()].assign(score=10 * d.n_past + ls)}
    picks, used = {}, set()
    for k in PICK_ORDER:
        c = C[k][~C[k].gacc.isin(used)].sort_values("score", ascending=False)
        if len(c):
            picks[k] = c.iloc[0]; used.add(c.iloc[0].gacc)
    import sqlite3
    db = R.DATA / "fpa_fod_7th" / "sqlite" / "Data" / "FPA_FOD_20260615.sqlite"
    ids = ",".join(str(int(r.FOD_ID)) for r in picks.values())
    names = pd.read_sql(f"select FOD_ID, FIRE_NAME from Fires where FOD_ID in ({ids})", sqlite3.connect(db)).set_index("FOD_ID").FIRE_NAME
    return [(k, picks[k], names.get(int(picks[k].FOD_ID))) for k in SCEN if k in picks]


M_RAMP = ["#C3D4EA", "#93B2D9", "#6690C5", "#3A6DAE", "#0F4D92"]           # sequential, light -> regime blue (as the flood F1)
CASE_G = "SACC"                                                               # F1 c: the median-p* GACC of YEAR


def fig_procedure(f, U, shapes):
    cut, natc = cutoffs(f)
    su, SC, _ = R.unit_curves(f, ["gacc", "FIRE_YEAR"])
    cutg = 1 - R.GRID
    S = pd.read_csv(HERE / "summary.csv"); S = S[S.scheme == RG]
    fig = plt.figure(figsize=(M.DOUBLE, 6.0))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.85, 1.0], hspace=0.34, top=0.95, bottom=0.08)
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.25, 1.0], wspace=0.22)
    bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.45, 1.0], wspace=0.3)

    # a: the GACCs, each coloured by the cut-off p* it uses in YEAR
    ax = fig.add_subplot(top[0], projection=M.CONUS)
    M.basemap(ax, M.CONUS_EXT, scale="50m"); M.graticule(ax, 10, 5, size=5.4, ylim=(24, 47.5))
    pY = cut.xs(YEAR, level="FIRE_YEAR").pstar
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("p", M_RAMP)
    norm = plt.matplotlib.colors.LogNorm(0.01, 0.05)
    for g, geom in shapes.items():
        v = pY.get(g, np.nan)
        ax.add_geometries([geom], crs=ccrs.PlateCarree(), facecolor=cmap(norm(v)) if np.isfinite(v) else "#E6E3DA",
                          edgecolor="white", linewidth=0.6, zorder=1)
    for g, col in SHOW.items():
        ax.add_geometries([shapes[g]], crs=ccrs.PlateCarree(), facecolor="none", edgecolor=col, linewidth=1.5, zorder=2)
        ax.text(*LABEL_AT[g], GNAME[g], transform=ccrs.PlateCarree(), fontsize=5.8, fontweight="bold", ha="center", va="center",
                color=col, zorder=6, path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")])
    big = f[(f.FIRE_YEAR == YEAR) & f[R.TARGET]]
    ax.scatter(big.LONGITUDE, big.LATITUDE, s=0.6, c="#272727", linewidths=0, transform=ccrs.PlateCarree(), zorder=4, alpha=0.5)
    M.head(ax, "a", "Decision units: each GACC has its own cut-off p*",
           f"9 NIFC Geographic Area Coordination Centers; dots: the {len(big):,} large fires of {YEAR}")
    axa = ax

    # b: calibration of p* in the three outlined GACCs
    ax = fig.add_subplot(top[1])
    past = ((su.FIRE_YEAR >= R.CALIB_FROM) & (su.FIRE_YEAR < YEAR)).to_numpy()
    for k in np.where(past & su.gacc.isin(SHOW).to_numpy())[0]:
        ax.plot(cutg, SC[k], color=SHOW[su.gacc[k]], lw=0.3, alpha=0.3)
    for i, (g, c_) in enumerate(SHOW.items()):
        Cs = SC[past & (su.gacc == g).to_numpy()]
        infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
        l = R.GRID[np.argmax(infl <= A)]
        ax.plot(cutg, infl, color=c_, lw=1.4)
        ax.plot([1 - l, 1 - l], [0, A], color=c_, lw=0.8, ls=":")
        ax.plot(1 - l, A, "o", ms=3, color=c_, zorder=5)
        ax.annotate(f"{1 - l:.3f}", (1 - l, A), xytext=(-2, 4 + 10 * (i % 2)), textcoords="offset points", fontsize=5.6, ha="right", va="bottom",
                    color="#272727", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.axhline(A, color=M.C["alpha"], lw=0.7, ls="--"); ax.text(0.9, A + 0.02, f"α = {A}", color=M.C["alpha"], fontsize=5.8, ha="right")
    ax.set_xscale("log"); ax.set_xlim(1e-3, 1); ax.set_ylim(0, 1); ax.tick_params(labelsize=6)
    ax.set_xlabel("Flag cut-off p*  (larger p* = fewer flags)", fontsize=6.6); ax.set_ylabel("Share of large fires not flagged", fontsize=6.6)
    M.head(ax, "b", "Choosing p* from earlier years", f"for {YEAR}: largest p* with (ΣL + 1)/(n + 1) ≤ α")
    axb = ax
    fig.canvas.draw()                                                   # the map keeps its aspect: b takes its height
    pa, pb = axa.get_position(), axb.get_position()
    axb.set_position([pb.x0, pa.y0, pb.width, pa.height])
    cax = fig.add_axes([pa.x0 + 0.01, pa.y0 - 0.05, pa.width * 0.32, 0.011])
    cb = fig.colorbar(plt.matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0.01, 0.02, 0.05]); cb.set_ticklabels(["0.01", "0.02", "0.05"]); cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=5.4, length=2, pad=1); cb.outline.set_linewidth(0.4)
    cax.text(1.04, 0.5, f"p* in {YEAR} (darker = fewer flags)", transform=cax.transAxes, fontsize=5.6, va="center", ha="left")

    # c: one GACC-year under the rule: every fire's predicted probability at discovery against the cut-off p*
    d = f[(f.gacc == CASE_G) & (f.FIRE_YEAR == YEAR)]
    ps = float(pY[CASE_G])
    lg = d[R.TARGET].to_numpy(); pv = d.p.clip(1e-4, 0.999).to_numpy()
    edges = np.r_[np.geomspace(1e-4, ps, 23)[:-1], np.geomspace(ps, 1, 17)]       # one bin edge exactly at p*
    cc = GridSpecFromSubplotSpec(2, 1, subplot_spec=bot[0], hspace=0.12)
    # colour = decision (red: flagged, a warning; grey: not flagged); shade = outcome (dark: large fires, light: small)
    rows = [("large fires (≥ 100 ac)", lg, "#5A5A5A", M.C["alpha"], "missed", "warned"),
            ("small fires", ~lg, "#CFCFCF", "#E8A9A8", "quiet", "flagged")]  # noqa
    axs = []
    for i, (name, m, c_lo, c_hi, w_lo, w_hi) in enumerate(rows):
        ax = fig.add_subplot(cc[i]); axs.append(ax)
        h, _ = np.histogram(pv[m], edges)
        ax.axvspan(ps, 1, color="#FBF0F0", lw=0, zorder=0)                           # the FLAG side
        lo_ = edges[:-1] < ps
        ax.bar(edges[:-1][lo_], h[lo_], width=np.diff(edges)[lo_], align="edge", color=c_lo, lw=0)
        ax.bar(edges[:-1][~lo_], h[~lo_], width=np.diff(edges)[~lo_], align="edge", color=c_hi, lw=0)
        ax.axvline(ps, color=M.C["regime"], lw=1.0, ls="--", zorder=5)
        ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, h.max() * 1.45)
        n_lo, n_hi = int((m & (pv < ps)).sum()), int((m & (pv >= ps)).sum())
        kw = dict(transform=ax.transAxes, fontsize=6.0, va="top", color="#272727")
        ax.text(0.02, 0.95, f"{w_lo}: {n_lo:,}" + (f" ({n_lo / m.sum():.0%}, the risk)" if i == 0 else ""), ha="left",
                fontweight="bold" if i == 0 else "normal", **kw)
        ax.text(0.98, 0.95, f"{w_hi}: {n_hi:,}" + (f" ({n_hi / m.sum():.0%}, cost)" if i == 1 else ""), ha="right",
                fontweight="bold" if i == 1 else "normal", **kw)
        ax.set_ylabel(name.replace(" (", "\n("), fontsize=6.2)
        ax.tick_params(labelsize=6)
        if i == 0:
            ax.tick_params(labelbottom=False)
            ax.text(ps, 1.04, "p*", transform=blended(ax.transData, ax.transAxes), fontsize=6.4, color=M.C["regime"], ha="center",
                    va="bottom", fontweight="bold")
            ax.text(ps / 1.25, 1.04, "← no flag", transform=blended(ax.transData, ax.transAxes), fontsize=6.4, ha="right", va="bottom",
                    color="#4D4D4D", fontweight="bold")
            ax.text(ps * 1.25, 1.04, "FLAG →", transform=blended(ax.transData, ax.transAxes), fontsize=6.4, ha="left", va="bottom",
                    color=M.C["alpha"], fontweight="bold")
    axs[1].set_xlabel("Predicted probability, at discovery, that the fire reaches 100 acres", fontsize=6.6)
    M.head(axs[0], "c", f"The rule for each new fire: {GNAME[CASE_G]}, {YEAR}",
           f"FLAG a fire when its predicted probability ≥ p* = {ps:.3f} (from b); bars: number of fires", lift=12)
    axc = axs[0]

    # d: risk budget over alpha
    ax = fig.add_subplot(bot[1])
    dg = S[(S.audit != "ALL") & np.isclose(S.alpha, A)]
    ax.scatter(dg.mean_cost, dg.mean_loss, s=7, color=M.C["regime"], alpha=0.35, lw=0, zorder=2, label=f"one GACC (α = {A})")
    ax.axhline(A, color=M.C["alpha"], lw=0.7, ls="--", zorder=1)
    pool = S[S.audit == "ALL"].sort_values("alpha")
    ax.plot(pool.mean_cost, pool.mean_loss, color=M.C["regime"], lw=1.2, marker="o", ms=3, zorder=3, label="all GACCs")
    for _, r in pool.iterrows():
        ax.annotate(f"α = {r.alpha:g}", (r.mean_cost, r.mean_loss), xytext=(4, 3), textcoords="offset points", fontsize=5.6,
                    fontweight="bold" if np.isclose(r.alpha, A) else "normal", color="#272727", va="bottom", ha="left")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.4); ax.tick_params(labelsize=6)
    ax.set_xlabel("Share of small fires flagged (cost)", fontsize=6.6); ax.set_ylabel("Share of large fires not flagged", fontsize=6.6)
    ax.legend(loc="upper right", fontsize=5.6, handlelength=1.2, borderaxespad=0.2, framealpha=0.9, edgecolor="none")
    M.head(ax, "d", "Choosing α: misses vs flags", f"{R.SCORE_FROM}-2024, GACC-year means", lift=12)
    fig.canvas.draw()
    M.align_grid(fig, axa, axb, axs, ax)                               # a|b over c|d: shared edges
    # d: level with c (top and bottom, so the headers align), as close to square as the width allows
    M.save_pub(fig, FIG, "fire_F1_procedure")


def fig_risk(U, shapes):
    S = pd.read_csv(HERE / "summary.csv"); S = S[(S.scheme == RG) & np.isclose(S.alpha, A)].set_index("audit")
    cmap, norm = M.loss_cmap(A)
    fig = plt.figure(figsize=(M.DOUBLE, 5.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], width_ratios=[1.45, 1.0], hspace=0.42, wspace=0.24)
    m = U.groupby("gacc").loss.mean()
    ax = conus_axes(fig, gs[0, 0], shapes, "Mean share of large fires missed, 2015–2024", "a")
    for g, geom in shapes.items():
        ax.add_geometries([geom], crs=ccrs.PlateCarree(), facecolor=cmap(norm(m[g])), edgecolor="white", linewidth=0.4, zorder=2, alpha=0.9)
        c = geom.representative_point()
        ax.text(c.x, c.y, f"{g}\n{m[g]:.3f}", transform=ccrs.PlateCarree(), fontsize=5.6, ha="center", va="center", zorder=6,
                color="white" if m[g] < A / 2 else "#272727")
    cax = ax.inset_axes([0.36, -0.13, 0.62, 0.035])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal", ticks=M.loss_bins(A))
    cb.ax.tick_params(labelsize=5.6); cb.outline.set_linewidth(0.4); cb.set_label("share of large fires missed (black: α)", fontsize=5.8, labelpad=1)
    cb.ax.axvline(A, color="#272727", lw=0.9)

    ax = fig.add_subplot(gs[0, 1])
    ax.hist(U.loss.clip(upper=0.7), bins=np.linspace(0, 0.7, 29), color=COL["bar"], alpha=0.8, edgecolor="white", linewidth=0.3)
    ax.axvline(A, color=M.C["alpha"], lw=0.8, ls="--")
    st = U.status.value_counts()
    ax.text(0.97, 0.95, f"mean {U.loss.mean():.3f}\n{(U.loss > A).mean():.0%} of GACC-years > α\n{st.get('certified', 0)} certified, "
            f"{st.get('non_informative', 0)} non-informative,\n{st.get('deferred', 0)} deferred",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8)
    ax.set_xlabel("GACC-year miss rate"); ax.set_ylabel("GACC-years")
    M.mtitle(ax, "Risk over test units (dashed: α)"); M.label(ax, "b", x=-0.18)

    ax = fig.add_subplot(gs[1, 0])
    y = np.arange(len(ORDER))
    ax.barh(y, S.loc[ORDER, "mean_cost"], height=0.6, color=COL["cost"], alpha=0.75)
    for yi, g in zip(y, ORDER):
        ax.text(S.loc[g, "mean_cost"] + 0.01, yi, f"{S.loc[g, 'mean_cost']:.0%}", va="center", fontsize=5.8)
    ax.set_yticks(y); ax.set_yticklabels(ORDER); ax.invert_yaxis(); ax.set_xlim(0, 1.05)
    ax.set_xlabel("Share of small fires flagged, mean 2015–2024")
    M.mtitle(ax, "Cost: small fires sent to escalated initial attack"); M.label(ax, "c", x=-0.08)

    ax = fig.add_subplot(gs[1, 1])
    for g in ORDER:
        d = U[U.gacc == g].sort_values("FIRE_YEAR")
        ax.plot(d.FIRE_YEAR, 1 - d.lam, color=SHOW.get(g, COL["thin"]), lw=1.2 if g in SHOW else 0.7, marker="o", ms=1.8)
        if g in SHOW:
            ax.text(d.FIRE_YEAR.iloc[-1] + 0.3, 1 - d.lam.iloc[-1], g, color=SHOW[g], fontsize=5.8, va="center")
    ax.set_yscale("log"); ax.set_xlabel("Year"); ax.set_ylabel("Flag cut-off p*"); ax.set_xlim(2014.6, 2026.2); ax.set_xticks(range(2016, 2025, 2))
    ax.text(0.02, 0.97, "light blue: other GACCs", transform=ax.transAxes, fontsize=5.8, color="#6A86A8", va="top")
    M.mtitle(ax, "Cut-offs from earlier years only"); M.label(ax, "d", x=-0.18)
    M.save_pub(fig, FIG, "fire_F2_risk")


def fig_compare(shapes):
    U = pd.read_csv(HERE / "units.csv"); S = pd.read_csv(HERE / "summary.csv")
    U, S = U[np.isclose(U.alpha, A)], S[np.isclose(S.alpha, A)]
    cmap, norm = M.loss_cmap(A)
    fig = plt.figure(figsize=(M.DOUBLE, 5.9))
    sa, sb, cax, bottom = M.compare_layout(fig, top_ratio=0.95)
    for spec, sch, head, letter in ((sa, GL, "Global CRC: one national cut-off", "a"),
                                    (sb, RG, "RegimeCRC: one cut-off per GACC", "b")):
        m = U[U.scheme == sch].groupby("gacc").loss.mean()
        ax = conus_axes(fig, spec, shapes, f"{head}\nworst GACC {m.idxmax()} {m.max():.3f}", letter)
        for g, geom in shapes.items():
            ax.add_geometries([geom], crs=ccrs.PlateCarree(), facecolor=cmap(norm(m[g])), edgecolor="white", linewidth=0.4, zorder=2, alpha=0.9)
            c = geom.representative_point()
            ax.text(c.x, c.y, f"{g}\n{m[g]:.3f}", transform=ccrs.PlateCarree(), fontsize=5.6, ha="center", va="center", zorder=6,
                    color="white" if m[g] < A / 2 else "#272727")
    M.loss_colorbar(fig, cax, "Mean share of large fires (≥ 100 ac) not flagged at discovery, 2015–2024 (black tick: α)", A)
    row = lambda sch, a: S[(S.scheme == sch) & (S.audit == a)].iloc[0]
    T = pd.DataFrame([dict(name="Pooled (CONUS)" if a == "ALL" else a,
                           **{f"{k}_{q}": getattr(row(sch, a), c) for k, sch in (("g", GL), ("r", RG), ("p", PL))
                              for q, c in (("loss", "mean_loss"), ("lo", "ci_lo"), ("hi", "ci_hi"), ("cost", "mean_cost"))},
                           r_def=row(RG, a).deferred) for a in ["ALL"] + ORDER])
    T.to_csv(HERE / "compare_table.csv", index=False)                 # read by EXP-005/cross_compare.py
    if "table" in sys.argv[1:]:
        plt.close(fig); return
    w = T.loc[T.g_loss[1:].idxmax(), "name"]
    series = pd.DataFrame({k: U[(U.scheme == sch) & (U.gacc == w)].set_index("FIRE_YEAR").loss for k, sch in (("g", GL), ("r", RG), ("p", PL))})
    series = series.rename_axis("t").reset_index()
    M.compare_panels(fig, bottom, T, series, w, A, "Share of small fires flagged\n(mean 2015–2024)", "GACC-year units", sep=1,
                     legend_loc=None)
    fig.text(0.5, 0.0, "Hollow markers: GACC plug-in (mean past miss rate <= α, no CRC correction); intervals: GACC-year bootstrap.",
             ha="center", fontsize=6.0, color="#4D4D4D")
    M.save_pub(fig, FIG, "fire_F3_compare")


def main():
    shapes = gacc_shapes()
    # 2026-10-13: the paper keeps F1 only; F2/F3 (and C5) are drawn with --all (earlier versions archived)
    if "compare" not in sys.argv[1:] and "table" not in sys.argv[1:]:
        f = pd.read_parquet(R.DATA / "fod_features.parquet")
        f["p"] = R.fit_predict(f)
        U = pd.read_csv(HERE / "units.csv"); U = U[(U.scheme == RG) & np.isclose(U.alpha, A)]
        fig_procedure(f, U, shapes)
        if "--all" in sys.argv[1:]:
            fig_risk(U, shapes)
    if "--all" in sys.argv[1:] or "compare" in sys.argv[1:] or "table" in sys.argv[1:]:
        fig_compare(shapes)


if __name__ == "__main__":
    main()
