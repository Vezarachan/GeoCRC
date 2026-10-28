"""Flood data figure (draft, Xiayin 2026-10-14): the size of the flood case and four documented floods up close.

(a) All 1,207 gauged basins (Caravan CAMELS + HYSETS, US and Canada) at their gauge, sized by the number of floods
    (observed flow >= the gauge's 2-year flow) in the scored water years 2007-2018, over the 17 HydroBASINS level-3
    regions; the four gauges of b-e are marked.
(b-e) One documented damaging flood each (from ../../known_events_gauges.csv, known_events.py): observed daily flow, the
    LSTM's 1-3-day peak forecast issued each evening, the flood level (observed 2-year flow) and the alert level of each
    rule at alpha 0.3 for that region and water year (m x the model's 2-year flow; m from units.csv). Whether each rule
    alerted 1-3 days before the flood began is written next to its level.
Inputs: units.csv, known_events_gauges.csv, <data root>/caravan/{pred.parquet,basins.csv}, HydroBASINS L3.
Output: out/flood_data.{png,pdf}. Not a main-text figure until Xiayin decides.

    python fig_flood_data.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import paths, load, basemap, NAMES, ALPHA
OUT, EXP, SHP, _ = paths()
sys.path.insert(0, EXP); sys.path.insert(0, str(Path(EXP).parents[1] / "src"))
import run as R
from regimecrc.figstyle import style, Heads, KNOWN, ZONE, ZONE_TXT, OK, BAD, NONE_GREY, NAT_GREY, GEO_BLUE, WIDTH_IN

# (gauge, short title, place) chosen to show the range of outcomes: all rules warn / calibration needed / only GeoCRC /
# the forecast itself misses (no rule can warn)
CASES = [("hysets_05BJ004", "Alberta, June 2013", "Elbow River at Bragg Creek, AB"),
         ("hysets_08171000", "Memorial Day flood, 2015", "Blanco River at Wimberley, TX"),
         ("hysets_08072730", "Hurricane Harvey, 2017", "Bear Creek near Barker, TX"),
         ("camels_01144000", "Hurricane Irene, 2011", "White River, West Hartford, VT")]
RULES = (("none", "No calibration", NONE_GREY, (0, (1.2, 1.2))), ("nat", "Standard CRC", NAT_GREY, "-"),
         ("geo", "GeoCRC", GEO_BLUE, "-"))


def flood_counts(P):
    rows = []
    for gid, g in P.groupby("gauge_id"):
        g = g.reset_index(drop=True); wy = np.asarray(R.water_year(g.date))
        q2, q2p = R.q2_of(g, wy)
        if not np.isfinite(q2):
            continue
        s, _ = R.runs(np.nan_to_num(g.q_obs.to_numpy(), nan=-1) >= q2)
        rows.append(dict(gauge_id=gid, floods=int((wy[s] >= 2007).sum()), q2=q2, q2p=q2p))
    return pd.DataFrame(rows)


def main():
    style()
    u, _, h = load(EXP, SHP)
    root = Path(R.DATA)
    P = pd.read_parquet(root / "pred.parquet"); P["date"] = pd.to_datetime(P.date)
    B = pd.read_csv(root / "basins.csv", dtype={"region": str})
    F = flood_counts(P).merge(B[["gauge_id", "gauge_lat", "gauge_lon", "area", "region"]], on="gauge_id")
    G = gpd.GeoDataFrame(F, geometry=gpd.points_from_xy(F.gauge_lon, F.gauge_lat), crs=4326).to_crs(h.crs)
    study = h[h.region.isin(B.region.unique())]

    fig = plt.figure(figsize=(WIDTH_IN, 4.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[2.15, 1, 1], hspace=0.62, wspace=0.55, left=0.01, right=0.93, top=0.86,
                          bottom=0.15)
    H = Heads(fig)

    # (a) map, framed on the gauges
    ax = fig.add_subplot(gs[:, 0])
    basemap(ax, h, G, pad=0.04)
    ax.set_anchor("N")
    study.boundary.plot(ax=ax, color="#BDBDBD", linewidth=0.4)
    sz = 0.5 + 0.45 * F.floods.clip(upper=30)
    ax.scatter(G.geometry.x, G.geometry.y, s=sz, c=KNOWN, alpha=0.5, linewidths=0, zorder=3)
    for k, (gid, _, _) in enumerate(CASES):
        g = G[G.gauge_id == gid].iloc[0]
        ax.scatter(g.geometry.x, g.geometry.y, s=30, facecolor="none", edgecolor=GEO_BLUE, linewidth=1.0, zorder=5)
        off = {"b": (5, 3), "c": (-9, -9), "d": (4, -9), "e": (5, 3)}["bcde"[k]]
        ax.annotate("bcde"[k], (g.geometry.x, g.geometry.y), xytext=off, textcoords="offset points", fontsize=7,
                    fontweight="bold", color=GEO_BLUE, zorder=6)
    for n in (2, 10, 30):                                                 # size key
        ax.scatter([], [], s=0.5 + 0.45 * n, c=KNOWN, alpha=0.5, linewidths=0, label=f"{n}{'+' if n == 30 else ''}")
    ax.legend(title="Floods per gauge,\n2007-2018", loc="lower right", fontsize=5.2, title_fontsize=5.2, handletextpad=0.2,
              borderaxespad=0.3, labelspacing=0.3, alignment="left")
    H.add(ax, "a", f"{len(B):,} gauged basins in {B.region.nunique()} regions",
          sub=f"Caravan CAMELS and HYSETS gauges (dots), HydroBASINS\nregions (lines); {F.floods.sum():,} floods above the "
              f"gauge's\n2-year flow in the scored water years 2007-2018", y=1.0)

    # (b-e) hydrographs
    U = u[u.alpha == ALPHA]
    G0 = pd.read_csv(Path(EXP) / "known_events_gauges.csv")
    for k, (gid, title, place) in enumerate(CASES):
        ax = fig.add_subplot(gs[k // 2, 1 + k % 2])
        g = P[P.gauge_id == gid].sort_values("date").reset_index(drop=True); f = F[F.gauge_id == gid].iloc[0]
        to_cms = f.area * 1000 / 86400                                     # mm/day -> m3/s
        s, _ = R.runs(np.nan_to_num(g.q_obs.to_numpy(), nan=-1) >= f.q2)
        pk = pd.Timestamp(G0[G0.gauge_id == gid].peak_date.iloc[0])
        i0 = s[(g.date[s] <= pk).to_numpy()][-1]; t0 = g.date[i0]; wy = int(np.asarray(R.water_year(pd.Series([t0])))[0])
        w = g[g.date.between(t0 - pd.Timedelta(days=9), t0 + pd.Timedelta(days=7))]
        ax.axvspan(t0 - pd.Timedelta(days=3.5), t0 - pd.Timedelta(days=0.5), color="#EBEBEB", zorder=0, lw=0)
        top = max(w.q_obs.max(), w.q_pred.max()) * to_cms * 1.6
        ax.fill_between([w.date.min(), w.date.max()], f.q2 * to_cms, top, color=ZONE, lw=0, zorder=0.5)
        ax.axhline(f.q2 * to_cms, color=ZONE_TXT, lw=0.7, ls=(0, (3, 2)), zorder=1)
        ax.plot(w.date, w.q_obs * to_cms, color=KNOWN, lw=1.1, zorder=4)
        ax.plot(w.date, w.q_pred * to_cms, color=KNOWN, lw=0.8, ls=(0, (2.5, 1.5)), zorder=4)
        lv = {"none": 1.0}
        for sch, key in (("Global CRC", "nat"), ("RegimeCRC (HydroBASINS)", "geo")):
            lv[key] = float(U[(U.scheme == sch) & (U.region == str(f.region)) & (U.wy == wy)].m.iloc[0])
        before = np.nan_to_num(g.q_pred.to_numpy()[max(i0 - 3, 0):i0], nan=-1)
        lo = min(w.q_obs.min(), lv["geo"] * f.q2p) * to_cms / 1.8
        ax.set_yscale("log"); ax.set_ylim(lo, top); ax.set_xlim(w.date.min(), w.date.max())
        labs = []
        for key, lab, col, ls in RULES:
            y = lv[key] * f.q2p * to_cms
            ax.axhline(y, color=col, lw=0.9, ls=ls, zorder=2)
            warned = bool((before >= lv[key] * f.q2p).any())
            labs.append([np.log(y / lo) / np.log(top / lo), "warned" if warned else "missed", OK if warned else BAD])
        labs.sort(key=lambda r: r[0])                                       # spread labels at least 0.085 apart
        for i in range(1, len(labs)):
            labs[i][0] = max(labs[i][0], labs[i - 1][0] + 0.085)
        for yf, txt, c in labs:
            ax.text(1.02, yf, txt, transform=ax.transAxes, fontsize=5, color=c, va="center", ha="left", clip_on=False)
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 3.0), numticks=8)); ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xticks([t0 - pd.Timedelta(days=7), t0, t0 + pd.Timedelta(days=7)])
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
        ax.tick_params(labelsize=5.4)
        if k % 2 == 0:
            ax.set_ylabel("Daily flow (m$^3$ s$^{-1}$)", fontsize=5.6, labelpad=1)
        ratio = G0[G0.gauge_id == gid].peak_ratio.iloc[0]
        H.add(ax, "bcde"[k], title, sub=f"{place}, {f.area:,.0f} km$^2$\npeak {ratio:.0f} x the 2-year flow", y=1.22)
    H.share("b", "c"); H.share("d", "e")
    H.share("a", "b")                                                     # map header on the b/c baseline

    # shared key
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hd = [Line2D([], [], color=KNOWN, lw=1.1, label="Observed flow"),
          Line2D([], [], color=KNOWN, lw=0.8, ls=(0, (2.5, 1.5)), label="LSTM forecast of the next 3 days' peak, issued that evening"),
          Patch(color=ZONE, label="Flood (above the 2-year flow)"), Patch(color="#EFEFEF", label="Warning window (1-3 days ahead)")]
    hd += [Line2D([], [], color=c, lw=0.9, ls=ls, label=f"Alert level: {lab}") for _, lab, c, ls in RULES]
    fig.legend(handles=hd, loc="lower center", ncol=4, fontsize=5.2, bbox_to_anchor=(0.5, 0.0), handlelength=2.2,
               columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(Path(OUT) / f"flood_data.{ext}", dpi=400)
    print("wrote", Path(OUT) / "flood_data.png")


if __name__ == "__main__":
    main()
