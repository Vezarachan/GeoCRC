"""EXP-001 figures for RegimeCRC, laid out like the Conformal Risk Control paper (examples on top, risk and cost
distributions below), with deferral shown explicitly: a region only certifies when enough earlier events exist there.

F1 (procedure)
    a  the two NSHM regions and the earlier events that calibrate the new event (2016 Pawnee);
    b  loss curves of those earlier events and the margin lambda RegimeCRC picks in each region;
    c  two events (CASES; one CEUS, one West): DYFI intensity against distance, IPE and IPE + lambda, certified area at
       MMI >= VI, underestimated boxes;
    d  risk budget per region: share of boxes underestimated against certified area for each alpha (alpha_sweep.csv).
    Explanations in CAPTIONS.md (figure review 2026-10-12; the 12-event gallery is no longer drawn).
F2 (risk and cost)
    a  share of DYFI boxes underestimated per event at its epicentre, events scored 2007-2024, deferred events marked;
    b  histograms of event losses by region (dashed line = alpha);
    c  cost: radius of the area certified at MMI >= VI, by region (the analogue of set size);
    d  margins chosen at each event from earlier events only, with deferred events marked.
F3 (Global CRC vs RegimeCRC and the regional plug-in, scored 2007-2024)
    a-b every event's share of DYFI boxes underestimated under one national margin and under the NSHM-region margins
        (same colour scale; x = deferred events); c mean event loss by region with event-bootstrap intervals, pooled row
        first; d every CEUS event over time; e cost: certified area at MMI >= VI per event. `python figures.py compare`
        draws F3 only.
R1 (2026-10-11): primary design = one unit per event, region of its epicentre (NSHM 2018), identical units for all rules
(EQ4, EQ6, FG1); F2a and F3a-b show events, not 100 km cells (FG9); deferred events are not drawn at a fake margin (FG11).
Inputs: run.py outputs (units.csv, summary.csv) and the D001b box table. Outputs: figures/eq_F1_procedure, eq_F2_risk, eq_F3_compare.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from regimecrc import plotting as M
from regimecrc import grid_cells, min_units
import run as R
from fetch import ipe_aw07

FIG = ROOT / "figures"
COL = {"West": "#2F6DB0", "CEUS": "#C47B2B", "covered": "#B9B9B9", "under": "#B2182B", "defer": "#7A7A7A"}
SCHEME, GLOB, PLUG = "RegimeCRC (NSHM)", "Global CRC", "Regional plug-in (NSHM)"     # R1 scheme names (run.r1_event_units)
TARGET = "us10006jxs"                                   # panels a-b: 2016 Pawnee, Oklahoma, M5.8
GALLERY = {"CEUS": [("se609212", "2011 Mineral, VA"), ("usp000jadn", "2011 Prague, OK"), ("us10006jxs", "2016 Pawnee, OK"),
                    ("se60324281", "2020 Sparta, NC"), ("ok2024cish", "2024 Prague, OK"), ("us7000ma74", "2024 Tewksbury, NJ")],
           "West": [("nc72282711", "2014 South Napa, CA"), ("us10009757", "2017 Lincoln, MT"), ("ci38457511", "2019 Ridgecrest, CA"),
                    ("uu60363602", "2020 Magna, UT"), ("us70008jr5", "2020 Stanley, ID"), ("nn00725272", "2020 Monte Cristo, NV")]}
CERT_MMI = 6.0


def nshm_line():
    return np.array(json.load(open(R.AUX / "nshm2014-2018_wus-ceus-boundary.geojson"))["geometry"]["coordinates"])


def load():
    """R1 primary design (run.r1_event_units): one unit per event, region of its epicentre (NSHM 2018), scored 2007-2024;
    every box of an event carries the event's RegimeCRC margin."""
    b = R.load()
    b["region"] = R.west_ceus(b.ev_lon, b.ev_lat, "2018")
    U = pd.read_csv(HERE / "units.csv")
    U["t"] = pd.to_datetime(U.time, utc=True, format="ISO8601")
    U["regime"] = U.region
    U = U[np.isclose(U.alpha.fillna(-1), R.ALPHA) | U.alpha.isna()]
    A = U[U.scheme == SCHEME].copy()
    b["lam"] = b.event.map(A.set_index("event").lam)
    return b, A, U


def event_curves(b):
    ev = b.groupby("event").agg(time=("time", "first"), region=("region", "first")).sort_values("time")
    C = np.array([R.step_curve(b.r[b.event == e].to_numpy(), R.GRID) for e in ev.index])
    return ev, C


def radius_km(mag, lam, level=CERT_MMI):
    r = np.linspace(0.1, 1500, 15000)
    ok = ipe_aw07(mag, r) + lam >= level
    return float(r[ok].max()) if ok.any() else 0.0


def mini_map(fig, spec, d, lam, region, show_scale):
    lon0, lat0, mag = d.ev_lon.iloc[0], d.ev_lat.iloc[0], d.mag.iloc[0]
    proj = ccrs.AzimuthalEquidistant(central_longitude=lon0, central_latitude=lat0)
    ax = fig.add_subplot(spec, projection=proj)
    half = float(np.clip(np.quantile(d.dist_km, 0.9) * 1.05, 120, 420)) * 1000
    ax.set_extent([-half, half, -half, half], crs=proj)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=M.C["ocean"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=M.C["land"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=M.C["coast"], linewidth=0.3, zorder=1)
    ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor=M.C["border"], linewidth=0.2, zorder=1)
    ax.gridlines(linewidth=0.2, color="#9A9A9A", alpha=0.5, linestyle="--")
    if np.isfinite(lam):
        under = (d.r > lam).to_numpy()
        ax.scatter(d.lon[~under], d.lat[~under], s=0.5, c=COL["covered"], linewidths=0, transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
        ax.scatter(d.lon[under], d.lat[under], s=0.8, c=COL["under"], linewidths=0, transform=ccrs.PlateCarree(), zorder=4, rasterized=True)
        rad = radius_km(mag, lam) * 1000
        t = np.linspace(0, 2 * np.pi, 180)
        ax.plot(rad * np.cos(t), rad * np.sin(t), transform=proj, color="#272727", lw=0.6, ls=(0, (3, 2)), zorder=5)
        txt, red = f"λ = {lam:.2f}\n{under.mean():.0%} underestimated", under.mean() > R.ALPHA
    else:
        ax.scatter(d.lon, d.lat, s=0.5, c="#D5D5D5", linewidths=0, transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
        ax.add_patch(Rectangle((-half, -half), 2 * half, 2 * half, transform=proj, facecolor="none", edgecolor=COL["defer"],
                               hatch="////", linewidth=0, alpha=0.35, zorder=4))
        txt, red = f"deferred:\n< {min_units(R.ALPHA)} earlier events", False
    ax.plot(0, 0, marker="*", ms=6, mfc="#FFD23F", mec="#272727", mew=0.5, transform=proj, zorder=6)
    ax.text(0.5, -0.04, txt, transform=ax.transAxes, ha="center", va="top", fontsize=5.8, color=COL["under"] if red else "#272727")
    if show_scale:
        M.scale_bar(ax, km=float(f"{half / 1000 * 0.6:.1g}"), loc=(0.06, 0.06))
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    return ax


CASES = [("us10006jxs", "2016 Pawnee, OK"), ("ci38457511", "2019 Ridgecrest, CA")]        # F1 c: one CEUS, one West event


def fig_procedure(b, A):
    ev, C = event_curves(b)
    tgt = b[b.event == TARGET].iloc[0]; t0 = tgt.time
    S = pd.read_csv(HERE / "alpha_sweep.csv"); S = S[S.scheme == "RegimeCRC"]
    fig = plt.figure(figsize=(M.DOUBLE, 6.8))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.15], hspace=0.36, top=0.95, bottom=0.08)
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.25, 1.0], wspace=0.22)
    bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.25, 1.0], wspace=0.3)
    past = (ev.time < t0).to_numpy()

    # a: the two NSHM regions and the earlier events the new event is calibrated on
    ax = fig.add_subplot(top[0], projection=M.CONUS)
    M.basemap(ax, M.CONUS_EXT, scale="50m"); M.graticule(ax, 10, 5, size=5.4, ylim=(24, 47.5))
    pe = b[b.time < t0].groupby("event").agg(lon=("ev_lon", "first"), lat=("ev_lat", "first"), n=("r", "size"), reg=("region", "first")).reset_index()
    for reg in ("West", "CEUS"):
        e = pe[pe.reg == reg]
        ax.scatter(e.lon, e.lat, s=2 + 2.2 * np.sqrt(e.n / 10), c=COL[reg], edgecolors="white", linewidths=0.3, alpha=0.9,
                   transform=ccrs.PlateCarree(), zorder=4)
    line = nshm_line()
    ax.plot(line[:, 0], line[:, 1], transform=ccrs.Geodetic(), color="#272727", lw=0.8, ls=(0, (4, 2)), zorder=3)
    n_w, n_c = int((past & (ev.region == "West").to_numpy()).sum()), int((past & (ev.region == "CEUS").to_numpy()).sum())
    pe_ = [plt.matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")]
    for reg, (lo_, la_), n_ in (("West", (-117.5, 46.0), n_w), ("CEUS", (-84.0, 43.0), n_c)):
        ax.text(lo_, la_, f"{reg}\n{n_} earlier events", transform=ccrs.PlateCarree(), fontsize=6.0, fontweight="bold", color=COL[reg],
                ha="center", va="center", zorder=6, path_effects=pe_, linespacing=1.1)
    for k, (eid, _) in enumerate(CASES):                                         # the events of c
        e0 = b[b.event == eid].iloc[0]
        x0_, y0_ = M.CONUS.transform_point(e0.ev_lon, e0.ev_lat, ccrs.PlateCarree())
        ax.plot(x0_, y0_, marker="o", ms=8, mfc="white", mec="#272727", mew=0.9, transform=M.CONUS, zorder=7)
        ax.text(x0_, y0_, str(k + 1), transform=M.CONUS, fontsize=5.4, fontweight="bold", color="#272727", ha="center", va="center", zorder=8)
    ax.text(-104.3, 30.0, "NSHM\nboundary", transform=ccrs.PlateCarree(), fontsize=5.2, color="#272727", ha="right", va="center",
            zorder=6, path_effects=pe_, linespacing=1.1)
    M.head(ax, "a", "Decision units: two NSHM ground-motion regions",
           f"dots: the {n_w + n_c} events before event 1, its calibration set; 1-2: the events in c")
    axa = ax

    # b: calibration of the margin in both regions
    ax = fig.add_subplot(top[1])
    for reg in ("West", "CEUS"):
        Cs = C[past & (ev.region == reg).to_numpy()]
        for c_ in Cs:
            ax.plot(R.GRID, c_, color=COL[reg], lw=0.3, alpha=0.22)
        infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
        lam = R.GRID[np.argmax(infl <= R.ALPHA)]
        assert abs(lam - A.set_index("event").lam[TARGET]) < 1e-9 or reg != A.set_index("event").region[TARGET]
        ax.plot(R.GRID, infl, color=COL[reg], lw=1.4)
        ax.plot([lam, lam], [0, R.ALPHA], color=COL[reg], lw=0.8, ls=":")
        ax.plot(lam, R.ALPHA, "o", ms=3, color=COL[reg], zorder=5)
        ax.annotate(f"{reg}: λ = {lam:.2f}", (lam, R.ALPHA), xytext=(3, 4), textcoords="offset points", fontsize=5.6, ha="left",
                    va="bottom", color="#272727", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.axhline(R.ALPHA, color=M.C["alpha"], lw=0.7, ls="--"); ax.text(0.05, R.ALPHA + 0.015, f"α = {R.ALPHA:g}", color=M.C["alpha"],
                                                                     fontsize=5.8, ha="left", va="bottom")
    ax.set_xlim(0, 4); ax.set_ylim(0, 1); ax.tick_params(labelsize=6)
    ax.set_xlabel("Margin λ added to the IPE (MMI units)", fontsize=6.4)
    ax.set_ylabel("Share of felt reports above issued", fontsize=6.6)
    M.head(ax, "b", "Choosing λ from earlier events", "for Pawnee: smallest λ with (ΣL + 1)/(n + 1) ≤ α")
    axb = ax
    fig.canvas.draw()
    pa, pb = axa.get_position(), axb.get_position()
    axb.set_position([pb.x0, pa.y0, pb.width, pa.height])

    # c: the decision after an event. Right after the event, before any felt report, each place is issued a conservative
    # intensity IPE + lambda; places issued MMI >= VI are inspected first. Left: the issued intensity as rings around the
    # epicentre; right: the same against distance, with lambda as the vertical lift of the IPE. Red: places that shook
    # more than issued (DYFI > IPE + lambda), the risk.
    LV = [(8, "VIII+"), (7, "VII"), (6, "VI"), (5, "V"), (4, "IV")]
    RING = ["#0F4D92", "#3A6DAE", "#6690C5", "#A9C1E1", "#DCE6F2"]              # sequential, darker = stronger
    cc = GridSpecFromSubplotSpec(2, 2, subplot_spec=bot[0], width_ratios=[1.0, 1.35], wspace=0.36, hspace=0.5)
    axs, maps = [], []
    for j, (eid, name) in enumerate(CASES):
        d = b[b.event == eid]; lam, mag, reg = float(d.lam.iloc[0]), float(d.mag.iloc[0]), d.region.iloc[0]
        rc = radius_km(mag, lam)
        under = (d.r > lam).to_numpy()
        lon0, lat0 = d.ev_lon.iloc[0], d.ev_lat.iloc[0]
        proj = ccrs.AzimuthalEquidistant(central_longitude=lon0, central_latitude=lat0)
        mp = fig.add_subplot(cc[j, 0], projection=proj); maps.append(mp)
        half = 420e3
        mp.set_extent([-half, half, -half, half], crs=proj)
        mp.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=M.C["ocean"], edgecolor="none", zorder=0)
        mp.add_feature(cfeature.LAND.with_scale("50m"), facecolor=M.C["land"], edgecolor="none", zorder=0)
        tt = np.linspace(0, 2 * np.pi, 180)
        for (lv, _), col in zip(LV[::-1], RING[::-1]):                              # widest ring first
            r_ = radius_km(mag, lam, level=lv) * 1e3
            if r_ > 0:
                mp.fill(r_ * np.cos(tt), r_ * np.sin(tt), transform=proj, facecolor=col, edgecolor="white", lw=0.4, alpha=0.85, zorder=1)
        mp.plot(rc * 1e3 * np.cos(tt), rc * 1e3 * np.sin(tt), transform=proj, color="#272727", lw=0.9, zorder=5)
        mp.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=M.C["coast"], linewidth=0.3, zorder=2)
        mp.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#8C8C8C", linewidth=0.25, zorder=2)
        mp.scatter(d.lon[~under], d.lat[~under], s=0.4, c="#9A9A9A", linewidths=0, transform=ccrs.PlateCarree(), zorder=3, rasterized=True)
        mp.scatter(d.lon[under], d.lat[under], s=2.0, c=M.C["alpha"], linewidths=0, transform=ccrs.PlateCarree(), zorder=4)
        mp.plot(0, 0, marker="*", ms=7, mfc="#FFD23F", mec="#272727", mew=0.5, transform=proj, zorder=6)
        mp.annotate("inspect\nfirst", xy=(rc * 1e3 * 0.71, -rc * 1e3 * 0.71), xycoords=proj._as_mpl_transform(mp), xytext=(14, -14),
                    textcoords="offset points", fontsize=5.4, fontweight="bold", color="#272727", ha="left", va="top", zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#272727"), linespacing=1.05,
                    path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")])
        M.scale_bar(mp, km=200, loc=(0.06, 0.06))
        for sp in mp.spines.values():
            sp.set_linewidth(0.4)
        mp.set_title(f"{j + 1}  {name}\n    M{mag:.1f}, {reg}", fontsize=6.2, loc="left", pad=2, color="#272727", fontweight="bold",
                     linespacing=1.15)

        ax = fig.add_subplot(cc[j, 1]); axs.append(ax)
        ax.axvspan(1, rc, color="#EEF3F9", lw=0, zorder=0)
        ax.scatter(d.dist_km[~under], d.cdi[~under], s=0.8, c="#BDBDBD", linewidths=0, zorder=2, rasterized=True)
        ax.scatter(d.dist_km[under], d.cdi[under], s=2.5, c=M.C["alpha"], linewidths=0, zorder=3)
        rr = np.geomspace(1, 1500, 300)
        ax.plot(rr, ipe_aw07(mag, rr), color="#8C8C8C", lw=1.0, zorder=4)
        ax.plot(rr, ipe_aw07(mag, rr) + lam, color=M.C["regime"], lw=1.3, zorder=4)
        x_ = 12.0
        ax.annotate("", xy=(x_, ipe_aw07(mag, x_) + lam), xytext=(x_, ipe_aw07(mag, x_)), zorder=6,
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=M.C["regime"], shrinkA=0, shrinkB=0, mutation_scale=6))
        if lam >= 1.5:                                                              # between the two curves when there is room
            ax.text(x_ / 1.12, ipe_aw07(mag, x_) + lam / 2, f"+ λ = {lam:.2f}", fontsize=5.6, color=M.C["regime"], ha="right",
                    va="center", fontweight="bold")
        else:
            ax.text(x_ * 1.15, ipe_aw07(mag, x_) + lam + 0.25, f"+ λ = {lam:.2f}", fontsize=5.6, color=M.C["regime"], ha="left",
                    va="bottom", fontweight="bold")
        ax.text(1.3, ipe_aw07(mag, 1.3) + lam + 0.2, "issued: IPE + λ", fontsize=5.4, color=M.C["regime"], ha="left", va="bottom")
        ax.text(1.3, ipe_aw07(mag, 1.3) - 0.7, "IPE (model)", fontsize=5.4, color="#6E6E6E", ha="left", va="top")
        ax.axhline(CERT_MMI, color="#8C8C8C", lw=0.6, ls=":", zorder=1)
        ax.text(1400, CERT_MMI + 0.1, "MMI VI", fontsize=5.2, color="#4D4D4D", va="bottom", ha="right")
        ax.text(rc * 1.08, 11.3, f"inspect first\n< {rc:.0f} km", fontsize=5.4, color="#272727", ha="left", va="top",
                linespacing=1.1)
        ax.set_xscale("log"); ax.set_xlim(1, 1500); ax.set_ylim(1, 11.5); ax.tick_params(labelsize=5.8)
        ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1000"])
        ax.set_ylabel("Intensity (MMI)", fontsize=6.2, labelpad=1)
        if j == 1:
            ax.set_xlabel("Distance from the epicentre (km)", fontsize=6.4)
        ax.set_title(f"reports above issued: {under.mean():.0%}\n(IPE alone: {(d.r > 0).mean():.0%})", fontsize=6.0, loc="left",
                     pad=2, color="#272727")
    M.head(maps[0], "c", "After an event: issued intensity and inspection priority",
           "region of the epicentre → λ (b) → issue IPE + λ → inspect first where ≥ MMI VI", lift=28)
    maps[1].legend(handles=[Patch(facecolor=c_, edgecolor="none", label=l_) for (_, l_), c_ in zip(LV, RING)]
                   + [Line2D([], [], color="#272727", lw=0.9, label="issued ≥ VI")],
                   title="issued MMI", title_fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=5.2,
                   frameon=False, handlelength=1.0, handleheight=0.8, labelspacing=0.2, columnspacing=0.8, borderaxespad=0.1)
    axs[1].legend(handles=[Line2D([], [], marker="o", ls="none", ms=2, color="#BDBDBD", label="felt report ≤ issued"),
                           Line2D([], [], marker="o", ls="none", ms=2.5, color=M.C["alpha"], label="felt report > issued: the risk")],
                  loc="lower left", fontsize=5.2, framealpha=0.95, edgecolor="none",
                  handletextpad=0.2, borderaxespad=0.2)
    axc_all = maps + axs

    # d: risk budget over alpha, per region (no pooling across the two regions)
    ax = fig.add_subplot(bot[1])
    for reg in ("West", "CEUS"):
        s = S[S.audit == reg].sort_values("alpha")
        ax.plot(s.area6_mean_km2 / 1e3, s.mean_loss, color=COL[reg], lw=1.2, marker="o", ms=2.8, zorder=3, label=reg)
        for _, r in s[s.alpha.isin([0.05, 0.1, 0.3, 0.5])].iterrows():
            on = np.isclose(r.alpha, R.ALPHA); w = reg == "West"
            ax.annotate(f"{r.alpha:g}", (r.area6_mean_km2 / 1e3, r.mean_loss),
                        xytext=(-4, -2) if w else (4, 2), textcoords="offset points", fontsize=5.4, fontweight="bold" if on else "normal",
                        color="#272727", va="top" if w else "bottom", ha="right" if w else "left")
    ax.set_xscale("log"); ax.set_xlim(0.3, 400); ax.set_ylim(0, 0.45); ax.tick_params(labelsize=6)
    ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Area issued MMI ≥ VI per event (1,000 km²)", fontsize=6.4)
    ax.set_ylabel("Share of felt reports above issued", fontsize=6.6)
    ax.legend(loc="upper right", fontsize=5.6, framealpha=0.9, edgecolor="none", handlelength=1.2)
    dfr = S[S.audit == "CEUS"].set_index("alpha").deferred
    fig.canvas.draw()
    fig.canvas.draw()
    ps_ = [a_.get_position() for a_ in axc_all]
    M.align_grid(fig, axa, axb, maps + axs, ax)                        # a|b over c|d: shared edges
    fig.canvas.draw()                                                   # d header on the same baseline as c's (anchored on map 1)
    off = (maps[0].get_position().y1 - ax.get_position().y1) * fig.get_size_inches()[1] * 72
    M.head(ax, "d", "Choosing α: misses vs inspection area",
           f"labels: α; CEUS defers {int(dfr[0.1])} events at α = 0.1, {int(dfr[0.05])} at 0.05", lift=28 + off)
    # d: level with c (top and bottom, so the headers align), as close to square as the width allows
    M.save_pub(fig, FIG, "eq_F1_procedure")


def event_map(fig, spec, U_s, title, letter, legend=True):
    """Event-level loss map (R1 FG9: the event is the guarantee unit, no cell-level loss surface): epicentre dots coloured by
    the event's share of boxes underestimated, size by magnitude; x = deferred events."""
    cmap, norm = M.loss_cmap(R.ALPHA)
    ax = fig.add_subplot(spec, projection=M.CONUS)
    M.basemap(ax, M.CONUS_EXT, scale="50m"); M.graticule(ax, 10, 5, size=5.5, ylim=(24, 47.5))
    line = nshm_line()
    ax.plot(line[:, 0], line[:, 1], transform=ccrs.Geodetic(), color="#272727", lw=0.7, ls=(0, (4, 2)), zorder=3)
    ok = U_s[U_s.lam.notna()].sort_values("loss")
    ax.scatter(ok.ev_lon, ok.ev_lat, s=4 + (ok.mag - 4.4) ** 2 * 9, c=[cmap(norm(v)) for v in ok.loss], edgecolors="#272727",
               linewidths=0.25, transform=ccrs.PlateCarree(), zorder=4)
    dfr = U_s[U_s.lam.isna()]
    ax.scatter(dfr.ev_lon, dfr.ev_lat, marker="x", s=22, color="#272727", lw=0.9, transform=ccrs.PlateCarree(), zorder=5)
    if legend:
        ax.legend(handles=[Line2D([], [], marker="x", ls="none", color="#272727", ms=4, label=f"deferred events ({len(dfr)})"),
                           Line2D([], [], color="#272727", lw=0.7, ls=(0, (4, 2)), label="NSHM WUS/CEUS boundary")],
                  loc="lower left", fontsize=5.8, frameon=True, framealpha=0.9, edgecolor="none")
    M.crs_note(ax, "EPSG 5070; dot = event at its epicentre, size = magnitude"); M.mtitle(ax, title); M.label(ax, letter)
    return ax


def fig_risk(b, A):
    fig = plt.figure(figsize=(M.DOUBLE, 5.4))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], width_ratios=[1.45, 1.0], hspace=0.40, wspace=0.24)
    ax = event_map(fig, gs[0, 0], A, f"Share of boxes underestimated, {A.loss.notna().sum()} certified events 2007–2024", "a")
    cax = ax.inset_axes([0.36, -0.13, 0.62, 0.035])
    M.loss_colorbar(fig, cax, "share of the event's boxes underestimated (black tick: α)", R.ALPHA)

    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.55)
    bins = np.linspace(0, 0.7, 15)
    for k, reg in enumerate(("West", "CEUS")):
        ax = fig.add_subplot(sub[k])
        d = A[A.audit == reg]
        ax.hist(d.loss.dropna().clip(upper=0.7), bins=bins, color=COL[reg], alpha=0.8, edgecolor="white", linewidth=0.3)
        ax.axvline(R.ALPHA, color=M.C["alpha"], lw=0.8, ls="--")
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
        ax.set_ylabel("Events")
        ax.text(0.97, 0.92, f"{reg}: mean {d.loss.mean():.3f}\n{d.loss.notna().sum()} certified, {d.lam.isna().sum()} deferred",
                transform=ax.transAxes, ha="right", va="top", fontsize=5.8)
        if k == 0:
            M.mtitle(ax, "Risk over test events (dashed: α)"); M.label(ax, "b", x=-0.2)
        else:
            ax.set_xlabel("Event loss (share of boxes underestimated)")

    ax = fig.add_subplot(gs[1, 0])
    ev = b.groupby("event")[["mag"]].first()
    cert = A[A.lam.notna()].drop(columns=["mag"], errors="ignore").join(ev, on="event")
    cert["radius"] = [radius_km(m, l) for m, l in zip(cert.mag, cert.lam)]
    rb = np.linspace(0, cert.radius.max() * 1.02, 22)
    for reg in ("West", "CEUS"):
        d = cert[cert.regime == reg]
        ax.hist(d.radius, bins=rb, color=COL[reg], alpha=0.65, edgecolor="white", linewidth=0.3,
                label=f"{reg}: median {d.radius.median():.0f} km")
    ax.set_xlabel("Radius certified at MMI ≥ VI (km)"); ax.set_ylabel("Events"); ax.legend(loc="upper right", fontsize=5.8)
    M.mtitle(ax, "Cost: size of the area sent for inspection"); M.label(ax, "c", x=-0.08)

    ax = fig.add_subplot(gs[1, 1])
    for reg in ("West", "CEUS"):
        d = A[A.regime == reg].drop_duplicates("event").sort_values("t")
        ok = d.lam.notna()
        ax.step(d.t[ok], d.lam[ok], where="post", color=COL[reg], lw=1.0, label=reg)
        if (~ok).any():                                     # R1 FG11: deferred events as a rug below the axis, not at a margin
            ax.scatter(d.t[~ok], np.full((~ok).sum(), 0.06), marker="|", s=40, color=COL[reg], lw=1.2,
                       label=f"{reg}: deferred (no margin)", zorder=4)
    ax.set_ylim(0, float(A.lam.max()) * 1.08); ax.set_ylabel("Margin λ (MMI units)"); ax.set_xlabel("Event date")
    ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right", fontsize=5.8, ncol=2)
    M.mtitle(ax, "Margins from earlier events only"); M.label(ax, "d", x=-0.2)
    M.save_pub(fig, FIG, "eq_F2_risk")


def boot_mean(v, n_boot=4000, seed=0):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    rng = np.random.default_rng(seed); bm = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return v.mean(), np.quantile(bm, 0.025), np.quantile(bm, 0.975)


def fig_compare(b, A, U):
    S = pd.read_csv(HERE / "summary.csv"); S = S[np.isclose(S.alpha.fillna(-1), R.ALPHA)]
    E = pd.read_csv(HERE / "eq3_certified_events.csv"); E = E[(E.level == 6) & np.isclose(E.alpha.fillna(-1), R.ALPHA)]
    fig = plt.figure(figsize=(M.DOUBLE, 5.9))
    sa, sb, cax, bottom = M.compare_layout(fig, top_ratio=0.95)
    row = lambda sch, a: S[(S.scheme == sch) & (S.audit == a)].iloc[0]
    event_map(fig, sa, U[U.scheme == GLOB], f"Global CRC: one national margin\nCEUS {row(GLOB, 'CEUS').mean_loss:.3f}, "
              f"West {row(GLOB, 'West').mean_loss:.3f}", "a", legend=False)
    event_map(fig, sb, A, f"RegimeCRC: one margin per NSHM region\nCEUS {row(SCHEME, 'CEUS').mean_loss:.3f}, "
              f"West {row(SCHEME, 'West').mean_loss:.3f}", "b")
    M.loss_colorbar(fig, cax, "Share of DYFI boxes underestimated per event (CDI > IPE + λ), 2007–2024 (black tick: α)", R.ALPHA)
    area = lambda sch, reg=None: E[(E.scheme == sch) & ((E.region == reg) if reg else True)].area_km2.mean() / 1000
    rows = [dict(name="Pooled (all events)", **{f"{k}_{q}": v for k, sch in (("g", GLOB), ("r", SCHEME), ("p", PLUG))
                                                for q, v in zip(("loss", "lo", "hi"), boot_mean(U[U.scheme == sch].loss))},
                 **{f"{k}_cost": area(sch) for k, sch in (("g", GLOB), ("r", SCHEME), ("p", PLUG))}, r_def=int(A.lam.isna().sum()))]
    for reg in ("West", "CEUS"):
        rows.append(dict(name=reg, **{f"{k}_{q}": getattr(row(sch, reg), c) for k, sch in (("g", GLOB), ("r", SCHEME), ("p", PLUG))
                                      for q, c in (("loss", "mean_loss"), ("lo", "ci_lo"), ("hi", "ci_hi"))},
                         **{f"{k}_cost": area(sch, reg) for k, sch in (("g", GLOB), ("r", SCHEME), ("p", PLUG))},
                         r_def=int(row(SCHEME, reg).deferred)))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / "compare_table.csv", index=False)                 # read by EXP-005/cross_compare.py
    if "table" in sys.argv[1:]:
        plt.close(fig); return
    ce = U[U.region == "CEUS"]
    series = pd.DataFrame({k: ce[ce.scheme == sch].set_index("t").loss for k, sch in (("g", GLOB), ("r", SCHEME), ("p", PLUG))})
    series = series.rename_axis("t").reset_index()
    series["deferred"] = series.r.isna()
    M.compare_panels(fig, bottom, T, series, "CEUS", R.ALPHA, "Certified area at MMI ≥ VI\n(1,000 km² per event)", "event units",
                     time_label="Event date", sep=1, legend_loc=None)
    fig.text(0.5, 0.0, "Identical units for all rules (one per event, region of the epicentre); hollow markers: regional plug-in (mean past "
             "loss <= α, no CRC correction); intervals: event bootstrap.", ha="center", fontsize=5.8, color="#4D4D4D")
    M.save_pub(fig, FIG, "eq_F3_compare")


def main():
    b, A, U = load()
    # 2026-10-13: the paper keeps F1 only; F2/F3 (and C5) are drawn with --all (earlier versions archived)
    if "compare" not in sys.argv[1:] and "table" not in sys.argv[1:]:
        fig_procedure(b, A)
        if "--all" in sys.argv[1:]:
            fig_risk(b, A)
    if "--all" in sys.argv[1:] or "compare" in sys.argv[1:] or "table" in sys.argv[1:]:
        fig_compare(b, A, U)


if __name__ == "__main__":
    main()
