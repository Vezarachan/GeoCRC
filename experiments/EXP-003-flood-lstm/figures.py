"""EXP-003 figures: LSTM flood alerts, RegimeCRC on HydroBASINS level-3 regions (US + Canada). Main risk: share of floods
not warned 1-3 days ahead (cost: false alarm ratio); with --far the same figures for the false alarm ratio (kept for later,
written to far_figures/ in this folder).

F1  a  the 17 HydroBASINS level-3 regions (decision units), coloured by the RegimeCRC multiplier m of water year YEAR,
       with the three regions of b outlined (lowest, median and highest m that year) and the four examples of c;
    b  calibration for YEAR: share of floods not warned against m for earlier region-years (thin) and (sum L + 1)/(n + 1)
       (bold), and the largest m with that <= alpha;
    c  four evenings t in a decision x outcome table (ALERT / no alert by flood / no flood): warned, false alarm, missed,
       correctly quiet; hydrograph against days from t, forecast peak, flood and alert levels; selection in scenario_cases;
    d  risk budget: pooled share of floods not warned against days on alert per basin-year for each alpha, with the
       regions at alpha (spans the two rows of c).
    Each panel carries a left-aligned title and one-line summary; explanations live in CAPTIONS.md (2026-10-12 review).
F2  RegimeCRC (HydroBASINS): a mean risk per region, b region-year risks, c cost (false alarm ratio, alerts per
    basin-year) per region, d cut-offs m from earlier years only.
F3  Global CRC vs RegimeCRC (HydroBASINS): maps, loss by region, the region where Global CRC fails most, cost.
C5  GeoRegime ablation and alpha: a GeoRegime regimes, b CV error by p, c regions above alpha, d cost, both against
    alpha for the three schemes.
R1 (2026-10-11): alpha = ALPHA (0.3, main-text value fixed by the authors); CRC with infeasible='conservative'; F1 and F2 show
RegimeCRC only; F3 adds the regional plug-in and a pooled row (FG7); text >= 5 pt (FG11); at alpha 0.3 a region defers only
in the cold start, so the sixth example is a flood warned thanks to a low regional cut-off instead of a deferral (FG12).
alpha = ALPHA. Inputs: run.py outputs, <data root>/caravan (basins, predictions,
HydroBASINS). Outputs: figures/flood_F1_procedure, flood_F2_risk, flood_F3_compare, flood_C5_georegime_alpha.

    python figures.py [compare] [--far] [--alpha 0.2] [--rp 5]     (alpha other than 0.3: F1-F3 to alpha_figures/, suffix _a20)
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patheffects  # noqa: F401
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory as blended
import cartopy.crs as ccrs
import cartopy.feature as cfeature

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
from regimecrc import plotting as M
from regimecrc import time_forward, min_units
import run as R

RISK = "far" if "--far" in sys.argv[1:] else "miss"
R.RP = int(sys.argv[sys.argv.index("--rp") + 1]) if "--rp" in sys.argv else 2
SFX = ("" if RISK == "miss" else "_far") + ("" if R.RP == 2 else f"_rp{R.RP}")
FIG = ROOT / "figures" if RISK == "miss" else HERE / "far_figures"
MULT = R.MULTS[RISK]
TXT = {"miss": dict(loss="share of floods not warned 1-3 days ahead", short="share of floods not warned", unit_loss="Region-year share of floods not warned",
                    cost="far", cost_label="False alarm ratio", f3_cost="days", f3_cost_label="Days on alert per basin-year", end="alert every day", end_short="every day",
                    curve="Share of floods not warned", rule="Each region takes the largest m (fewest alerts) with corrected misses ≤ α",
                    alpha_label="α (tolerated share of floods not warned)"),
       "far": dict(loss="false alarm ratio", short="false alarm ratio", f3_cost="miss", f3_cost_label="Floods not warned (share)", unit_loss="Region-year false alarm ratio", cost="miss", cost_label="Floods not warned (share)",
                   end="no alert", end_short="no alert", curve="False alarm ratio (monotonised)",
                   rule="Each region takes the smallest m with corrected false alarms ≤ α", alpha_label="α (false alarm ratio target)")}[RISK]
ALPHA = float(sys.argv[sys.argv.index("--alpha") + 1]) if "--alpha" in sys.argv else 0.30
ASUF = ("" if ALPHA == 0.30 else f"_a{round(ALPHA * 100):02d}") + ("" if R.RP == 2 else f"_rp{R.RP}")
if ASUF:
    FIG = HERE / ("alpha_figures" if R.RP == 2 else f"rp{R.RP}_figures")
YEAR = 2013                                                            # F1b target water year
NA = ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=40, standard_parallels=(20, 60))   # = ESRI:102008
EXT = [-135, -55, 24, 64]
NAMES = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie", "7030008720": "California",
         "7030014930": "Columbia", "7030073620": "Great Basin", "7030008710": "Colorado River", "7030049270": "Rio Grande",
         "7030022240": "Nelson-Saskatchewan", "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri",
         "7030046750": "Lower Mississippi", "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence",
         "7030038340": "US Northeast", "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
GLOBAL, REG, GEO = "Global CRC", "RegimeCRC (HydroBASINS)", None
# F1 b / F2: the regions with the lowest, median and highest RegimeCRC m in water year 2013 at alpha 0.3 (Rio Grande,
# Mississippi-Missouri, Great Basin); validated categorical slots
SHOW = {"7030049270": "#C47B2B", "7030047060": "#6D19A6", "7030073620": "#19A67B"}
OBS_COL, LSTM_COL = "#1A1A1A", "#E69F00"                                  # hydrographs: observed black, forecast orange (Okabe-Ito)


def load():
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    U = pd.read_csv(HERE / f"units{SFX}.csv", dtype={"region": str, "audit": str})
    S = pd.read_csv(HERE / f"summary{SFX}.csv", dtype={"audit": str})
    h = pd.concat([gpd.read_file(R.DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    h["region"] = h.HYBAS_ID.astype(str)
    h = h[h.region.isin(B.region.unique())].to_crs(NA.proj4_init)
    h["geometry"] = h.geometry.simplify(4000)
    global GEO
    GEO = next(s for s in U.scheme.unique() if s.startswith("GeoRegime"))
    order = list(h.assign(x=h.geometry.centroid.x).sort_values("x").region)
    return B, U, S, h, order


def na_axes(fig, spec, title, letter):
    ax = fig.add_subplot(spec, projection=NA)
    ax.set_extent(EXT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=M.C["ocean"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=M.C["land"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAKES.with_scale("50m"), facecolor=M.C["water"], edgecolor="none", zorder=0.5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=M.C["border"], linewidth=0.4, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=M.C["coast"], linewidth=0.3, zorder=3)
    M.graticule(ax, 20, 10, size=5.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    M.crs_note(ax, "North America Albers equal-area (ESRI:102008)"); M.mtitle(ax, title); M.label(ax, letter)
    return ax


PALE = ["#E3DCCB", "#CFD9E6", "#D9E4D2", "#EAD5D0"]
SHOW_OFF = {"7030049270": (-820e3, -40e3), "7030047060": (120e3, -420e3), "7030073620": (-60e3, 330e3)}   # F1 a labels
OFFSET = {"7030049270": (-350e3, 120e3), "7030047840": (-230e3, -190e3), "7030046750": (-330e3, 230e3), "7030042040": (300e3, -230e3),
          "7030038340": (330e3, -60e3), "7030014250": (-480e3, 60e3), "7030073620": (170e3, 110e3), "7030034530": (180e3, -60e3),
          "7030014930": (170e3, -330e3), "7030022240": (0, 230e3), "7030034520": (-720e3, 170e3), "7030047060": (-200e3, 260e3), "8030009560": (60e3, -230e3)}


def four_colours(h):
    """Greedy colouring of touching regions with 4 pale fills."""
    col, regs = {}, list(h.region)
    geo = dict(zip(h.region, h.geometry.buffer(5000)))
    for r in regs:
        used = {col[o] for o in col if geo[r].intersects(geo[o])}
        col[r] = next(c for c in range(len(PALE)) if c not in used)
    return {r: PALE[c] for r, c in col.items()}


def region_map(ax, h, values=None, alpha=ALPHA, labels=True, fs=4.8, avoid=()):
    cmap, norm = M.loss_cmap(alpha)
    pale = four_colours(h) if values is None else {}
    for _, r in h.iterrows():
        fc = cmap(norm(values[r.region])) if values is not None and np.isfinite(values.get(r.region, np.nan)) else pale.get(r.region, "#E6E3DA")
        ax.add_geometries([r.geometry], crs=NA, facecolor=fc, edgecolor="white", linewidth=0.5, zorder=1, alpha=0.95)
        if labels:
            c = r.geometry.representative_point()
            dx, dy = OFFSET.get(r.region, (0, 0)) if values is None else (0, 0)
            txt = NAMES[r.region] if values is None else f"{values[r.region]:.2f}"
            while any(abs(c.x + dx - px) < 60e3 * len(txt) / 2 + 150e3 and abs(c.y + dy - py) < 170e3 for px, py in avoid):
                dy -= 120e3                                                      # step a label away from a site marker
            ax.text(c.x + dx, c.y + dy, txt, transform=NA, fontsize=fs, ha="center", va="center", zorder=6,
                    color="#272727" if values is None or values[r.region] >= alpha / 2 else "white")


def curves_by_region(B):
    P = pd.read_parquet(R.DATA / "pred.parquet")
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], MULT)
    Rg, Rc, Ri = R.pool(T, AL, FA, MI, ["region", "wy"], RISK)
    return P, T, AL, FA, MI, Rg, Rc, Ri


SCEN = {"hit": ("Flood, warned 1-3 days ahead", "#1B7837"),
        "miss": ("Flood, not warned (miss)", "#B2182B"),
        "late": ("Flood came after the warned days", "#7B4F9E"),
        "false": ("No flood, alert issued (false alarm)", "#E08214"),
        "quiet": ("No flood, no alert", "#767676"),
        "low": ("Flood warned thanks to a low regional level", "#8C6D31")}
PICK_ORDER = ("low", "late", "miss", "hit", "false", "quiet")        # rarest first; one region per outcome


def events(qo, qp, q2, q2p, m):
    """Verified and false alert-event starts (events without observations dropped) for cut-off m."""
    if not np.isfinite(m):
        return np.array([], int), np.array([], int)
    st, known, ver = R.alert_events(qo, qp, q2, q2p, m)
    return st[known & ver], st[known & ~ver]


def regional_cutoffs(Rg, Rc):
    """RegimeCRC cut-off m per region and water year (NaN = deferred) and the number of earlier calibration years."""
    score = (Rg.wy >= R.CALIB_FROM).to_numpy(); calib = score & R.has_loss(Rc)      # R6 X1: only years with floods calibrate
    lam, _ = time_forward(Rg.wy.to_numpy(), Rg.region.to_numpy(), Rc, R.GRID, ALPHA, calib=calib, score=score, infeasible="conservative")
    k = R.k_of(lam)
    C = Rg[["region", "wy"]].assign(m=np.where(k >= 0, MULT[np.clip(k, 0, None)], np.nan), flood=calib)[score].sort_values(["region", "wy"])
    C["n_past"] = C.groupby("region").flood.cumsum() - C.flood                    # earlier years with floods
    C = C.drop(columns="flood")
    return C.set_index(["region", "wy"])


def scenario_cases(B, P, cut, gm):
    """One example per outcome of the regional rule (basin-years with >= 95% observed days; scored years 2007-2018, the
    deferral example from the cold start), each from a different region. Scores favour clear, moderate cases (flood peaks
    of 1.3-4 times the flood level, so that the alert level stays readable): hit = alert issued 1-3 days before a fresh
    flood; miss = no alert before a fresh flood; late = a fresh alert that did not verify, with a flood 1-4 days after its
    window; false = a fresh alert clearly above the level with no flood for two weeks; quiet = a visible rise whose forecast
    stayed well below the level (50-85%), with no alert or flood around; low = a fresh flood warned 1-3 days ahead under
    its region's alert level but not under the highest regional level of that year nor the Global one (gm: Global m per
    water year)."""
    reg_of = B.set_index("gauge_id").region
    C = {k: [] for k in SCEN}
    top = cut.m.groupby(level="wy").max()
    for gid, g in P.groupby("gauge_id", sort=False):
        if gid not in reg_of.index:
            continue
        reg = reg_of[gid]; w = R.water_year(g.date); q2, q2p = R.q2_of(g, w)
        if not (np.isfinite(q2) and q2p > 0):
            continue
        qo, qp = g.q_obs.to_numpy(), g.q_pred.to_numpy(); n = len(qo)
        fl = np.nan_to_num(qo, nan=-1) >= q2
        fs_all, _ = R.runs(fl)
        seg = lambda x, a, b: x[max(a, 0):min(b + 1, n)]
        peak = lambda f: np.nanmax(qo[f:f + 4]) / q2
        shape = lambda f: min(peak(f), 2.5) - 0.5 * max(0.0, peak(f) - 4)               # moderate floods read best
        for y in range(R.CALIB_FROM, 2019):
            if (reg, y) not in cut.index:
                continue
            sel = np.where(w == y)[0]
            if len(sel) < 300 or np.isfinite(qo[sel]).mean() < 0.95:
                continue
            o, z = sel[0], sel[-1]
            m, n_past = cut.loc[(reg, y), "m"], int(cut.loc[(reg, y), "n_past"])
            fs = fs_all[(fs_all >= o + 7) & (fs_all <= z)]
            fs = np.array([f for f in fs if not seg(fl, f - 7, f - 1).any()], int)         # fresh floods
            base = dict(gid=gid, reg=reg, wy=y, q2=q2, q2p=q2p, m=m, n_past=n_past, mtop=float(top.get(y, np.nan)))
            if not np.isfinite(m) or y < R.SCORE_FROM:
                continue
            lev = m * q2p
            if lev <= 0:
                continue                                                               # alert every day: no decision to show
            on = np.nan_to_num(qp, nan=-1) >= lev
            for f in fs:
                win = np.arange(f - R.LEAD, f)
                if on[win].any():
                    t = win[on[win]][0]
                    if not seg(on, t - 7, t - 1).any():
                        C["hit"].append({**base, "t": t, "f": f, "score": min(qp[t] / lev, 2) + shape(f)})
                        hi_lev = max(base["mtop"], gm.get(y, np.inf)) * q2p
                        if np.isfinite(hi_lev) and not (np.nan_to_num(qp[win], nan=-1) >= hi_lev).any():
                            C["low"].append({**base, "t": t, "f": f, "score": shape(f) + min(hi_lev / max(qp[t], 1e-6), 2)})
                else:
                    C["miss"].append({**base, "t": f - 1, "f": f, "score": shape(f) + 1 - qp[f - 1] / lev})
            s_, e_ = R.runs(on[o:z + 1])
            for s0, e0 in zip(s_ + o, e_ + o):
                if seg(on, s0 - 7, s0 - 1).any() or seg(fl, s0 - 7, s0).any() or not np.isfinite(seg(qo, s0 + 1, e0 + R.LEAD)).any():
                    continue
                if seg(fl, s0 + 1, e0 + R.LEAD).any():
                    continue                                                             # verified
                later = [f for f in fs_all if e0 + R.LEAD < f <= e0 + R.LEAD + 4]
                if later:
                    C["late"].append({**base, "t": s0, "f": int(later[0]), "score": shape(later[0]) + min(qp[s0] / lev, 2)})
                elif not seg(fl, s0 - 7, e0 + 14).any() and np.nanmax(seg(qo, s0 - 3, e0 + 14)) < 0.8 * q2:
                    C["false"].append({**base, "t": s0, "f": None, "score": min(qp[s0] / lev, 2.5)})
            cand = np.where((qp[o:z + 1] >= 0.5 * lev) & (qp[o:z + 1] <= 0.85 * lev))[0] + o
            best = None
            for t in cand:
                if not seg(on, t - 7, t + 14).any() and not seg(fl, t - 14, t + 14).any():
                    rise = np.nanmax(seg(qo, t - 3, t + 7)) / max(np.nanmin(seg(qo, t - 14, t - 3)), 1e-3)
                    if best is None or rise > best[1]:
                        best = (int(t), rise)
            if best:
                C["quiet"].append({**base, "t": best[0], "f": None, "score": min(best[1], 5)})
    picks, used = {}, set()
    for k in PICK_ORDER:
        for c in sorted(C[k], key=lambda c: -c["score"]):
            if c["reg"] not in used:
                picks[k] = c; used.add(c["reg"]); break
    return [(k, picks[k]) for k in SCEN if k in picks]


def gauge_label(name, width=46):
    """Gauge name without parenthetical notes, cut at a word boundary (R1 FG11: no mid-word truncation)."""
    n = str(name).split("(")[0].strip()
    if len(n) <= width:
        return n
    return n[:width].rsplit(" ", 1)[0] + " ..."


def spread(ys, gap):
    """Label positions at least `gap` apart, in the order of ys."""
    o = np.argsort(ys); y = np.asarray(ys, float)[o]
    for k in range(1, len(y)):
        y[k] = max(y[k], y[k - 1] + gap)
    out = np.empty_like(y); out[o] = y
    return out


F1_KINDS = {"hit": "warned", "false": "false alarm: a cost", "miss": "missed: counts in the risk",
            "quiet": "correctly quiet"}                     # F1 c, row-major in a decision x outcome table
M_RAMP = ["#C3D4EA", "#93B2D9", "#6690C5", "#3A6DAE", "#0F4D92"]           # sequential, light -> regime blue


head = M.head


def fig_procedure(B, U, S, h, order, P, T, AL, FA, MI, Rg, Rc):
    cut = regional_cutoffs(Rg, Rc)
    gm = U[(U.scheme == GLOBAL) & (U.alpha == ALPHA)].groupby("wy").m.first()
    raw = dict(scenario_cases(B, P, cut, gm))
    cases = [(k, raw[k]) for k in F1_KINDS]
    Bi = B.set_index("gauge_id")
    fig = plt.figure(figsize=(M.DOUBLE, 5.9))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.0], hspace=0.5, top=0.95, bottom=0.1)
    top = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.25, 1.0], wspace=0.22)
    bot = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.45, 1.0], wspace=0.38)

    # a: the partition, each region coloured by the m it uses in water year YEAR
    ax = fig.add_subplot(top[0], projection=NA)
    ax.set_extent(EXT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=M.C["ocean"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=M.C["land"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=M.C["border"], linewidth=0.4, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=M.C["coast"], linewidth=0.3, zorder=3)
    M.graticule(ax, 20, 10, size=5.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5)
    mY = cut.xs(YEAR, level="wy").m
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("m", M_RAMP)
    norm = plt.matplotlib.colors.Normalize(0.2, 0.95)
    for _, r in h.iterrows():
        v = mY.get(r.region, np.nan)
        ax.add_geometries([r.geometry], crs=NA, facecolor=cmap(norm(v)) if np.isfinite(v) else "#E6E3DA", edgecolor="white",
                          linewidth=0.6, zorder=1)
    for _, r in h[h.region.isin(SHOW)].iterrows():                        # the regions of b, outlined in their b colour
        ax.add_geometries([r.geometry], crs=NA, facecolor="none", edgecolor=SHOW[r.region], linewidth=1.5, zorder=2)
        c_ = r.geometry.representative_point(); dx, dy = SHOW_OFF.get(r.region, (0, 0))
        ax.text(c_.x + dx, c_.y + dy, NAMES[r.region], transform=NA, fontsize=5.8, fontweight="bold", ha="center", va="center",
                color=SHOW[r.region], zorder=6, path_effects=[plt.matplotlib.patheffects.withStroke(linewidth=1.6, foreground="white")])
    ax.scatter(B.gauge_lon, B.gauge_lat, s=0.5, c="#272727", linewidths=0, transform=ccrs.PlateCarree(), zorder=4, alpha=0.45)
    for k, (kind, c) in enumerate(cases):
        x, y = NA.transform_point(Bi.gauge_lon[c["gid"]], Bi.gauge_lat[c["gid"]], ccrs.PlateCarree())
        ax.plot(x, y, marker="o", ms=7, mfc="white", mec="#272727", mew=0.9, transform=NA, zorder=7)
        ax.text(x, y, str(k + 1), transform=NA, fontsize=5.0, fontweight="bold", color="#272727", ha="center", va="center", zorder=8)
    head(ax, "a", "Decision units: each region has its own m", f"17 HydroBASINS level-3 regions, {len(B):,} basins")
    axa = ax

    # b: calibration of m in the three outlined regions
    ax = fig.add_subplot(top[1])
    wy = Rg.wy.to_numpy()
    past = (wy >= R.CALIB_FROM) & (wy < YEAR)
    x = MULT[:-1]
    for reg, col in SHOW.items():
        m = past & (Rg.region == reg).to_numpy()
        for c in Rc[m]:
            ax.plot(x, c[:-1], color=col, lw=0.3, alpha=0.35)
        infl = (Rc[m].sum(0) + 1) / (m.sum() + 1)
        k = int(np.argmax(infl <= ALPHA)) if (infl <= ALPHA).any() else len(R.GRID) - 1
        mk = f"{MULT[k]:.2f}" if 0 < MULT[k] < np.inf else TXT["end"]
        ax.plot(x, infl[:-1], color=col, lw=1.4, label=f"{NAMES[reg]}  {mk}")
        if 0 < MULT[k] < np.inf:
            ax.plot([MULT[k]] * 2, [0, ALPHA], color=col, lw=0.8, ls=":")
            ax.plot(MULT[k], ALPHA, "o", ms=3, color=col, zorder=5)
            ax.annotate(mk, (MULT[k], ALPHA), xytext=(-2, 4), textcoords="offset points", fontsize=5.6, ha="right", va="bottom",
                        color="#272727", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.axhline(ALPHA, color=M.C["alpha"], lw=0.7, ls="--"); ax.text(4.8, ALPHA + 0.02, f"α = {ALPHA}", color=M.C["alpha"], fontsize=5.8, ha="right")
    xt = [0.1, 0.3, 1, 3]
    ax.set_xscale("log"); ax.set_xlim(0.1, 5); ax.set_ylim(0, 1)
    ax.set_xticks(xt); ax.set_xticklabels([f"{v:g}" for v in xt]); ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    ax.tick_params(labelsize=6)
    ax.set_xlabel("Alert multiplier m", fontsize=6.6); ax.set_ylabel(TXT["curve"], fontsize=6.6)
    head(ax, "b", "Choosing m from earlier years", f"for {YEAR}: largest m with (ΣL + 1)/(n + 1) ≤ α")
    axb = ax

    # c: risk budget over alpha
    ax = fig.add_subplot(bot[1])
    Sr = S[S.scheme == REG]
    d = Sr[(Sr.audit != "ALL") & (Sr.alpha == ALPHA)]
    ax.scatter(d.days, d.mean_loss, s=7, color=M.C["regime"], alpha=0.35, lw=0, zorder=2, label=f"one region (α = {ALPHA})")
    ax.axhline(ALPHA, color=M.C["alpha"], lw=0.7, ls="--", zorder=1)
    pool = Sr[Sr.audit == "ALL"].sort_values("alpha")
    ax.plot(pool.days, pool.mean_loss, color=M.C["regime"], lw=1.2, marker="o", ms=3, zorder=3, label="all regions")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), fontsize=5.6, handlelength=1.2, borderaxespad=0.2, framealpha=0.9,
              edgecolor="none")
    for _, r in pool.iterrows():
        on = r.alpha == ALPHA; right = True
        ax.annotate(f"α = {r.alpha:g}", (r.days, r.mean_loss), xytext=(4, 3) if right else (-5, -3), textcoords="offset points", fontsize=5.6,
                    fontweight="bold" if on else "normal", color="#272727", va="bottom" if right else "top", ha="left" if right else "right")
    ax.set_xscale("log"); ax.set_xlim(3, 400); ax.set_ylim(0, 0.6)
    ax.set_xticks([3, 10, 30, 100, 300]); ax.set_xticklabels(["3", "10", "30", "100", "300"])
    ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter()); ax.tick_params(labelsize=6)
    ax.set_xlabel("Days on alert per basin-year", fontsize=6.6); ax.set_ylabel(TXT["curve"], fontsize=6.6)
    head(ax, "d", "Choosing α: misses vs alert days", "all regions, 2007-2018", lift=24)
    axd = ax

    fig.canvas.draw()                                                   # the map keeps its aspect: b and c take its height
    pa = axa.get_position()
    for a_ in (axb,):
        pb = a_.get_position(); a_.set_position([pb.x0, pa.y0, pb.width, pa.height])
    cax = fig.add_axes([pa.x0 + 0.01, pa.y0 - 0.05, pa.width * 0.32, 0.011])
    cb = fig.colorbar(plt.matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([0.25, 0.5, 0.75]); cb.ax.tick_params(labelsize=5.4, length=2, pad=1); cb.outline.set_linewidth(0.4)
    cax.text(1.04, 0.5, f"m in water year {YEAR} (darker = fewer alerts)", transform=cax.transAxes, fontsize=5.6, va="center", ha="left")

    # d: four evenings t under the rule
    gal = GridSpecFromSubplotSpec(2, 2, subplot_spec=bot[0], wspace=0.22, hspace=0.42)
    day = pd.Timedelta(days=1)
    OK, NO = SCEN["hit"][1], SCEN["miss"][1]
    gal_axes = []
    for j, (kind, c) in enumerate(cases):
        g = P[P.gauge_id == c["gid"]]
        QO, QP = g.q_obs.to_numpy(), g.q_pred.to_numpy()
        q2, q2p, m, t = c["q2"], c["q2p"], c["m"], c["t"]
        lev = m * q2p
        lo, hi = max(t - 12, 0), min(t + 12, len(QO))
        x = np.arange(lo, hi) - t                                                    # days from evening t
        ax = fig.add_subplot(gal[j // 2, j % 2]); gal_axes.append(ax)
        ax.plot(x[x <= 0], QO[lo:t + 1], color=OBS_COL, lw=1.0, zorder=3)
        ax.plot(x[x >= 0], QO[t:hi], color="#B5B5B5", lw=1.0, zorder=3)
        ax.add_patch(Rectangle((0.5, 0), R.LEAD, QP[t], facecolor=LSTM_COL, alpha=0.35, lw=0, zorder=2))   # forecast:
        ax.hlines(QP[t], 0.5, R.LEAD + 0.5, color=LSTM_COL, lw=1.6, zorder=6)                       # flow up to its top
        ax.axvline(0, color="#4D4D4D", lw=0.5, zorder=2)
        ax.axhline(q2, color=M.C["alpha"], lw=0.8, ls=":", zorder=1)
        ax.axhline(lev, color=M.C["regime"], lw=0.8, ls="--", zorder=1)
        top_ = np.nanmax(np.r_[QO[lo:hi], QP[t], q2, lev]) * 1.12
        for yv, col, txt in ((q2, M.C["alpha"], "flood level"), (lev, M.C["regime"], "alert level")):
            ax.text(-11.5, yv + 0.02 * top_, txt, fontsize=5.4, color=col, ha="left", va="bottom", zorder=4)
        ax.set_xlim(-12, 11.5); ax.set_ylim(0, top_)
        ax.set_xticks([-10, 0, 3, 10]); ax.set_xticklabels(["t-10", "t", "t+3", "t+10"])
        ax.tick_params(labelsize=5.6)
        ax.set_title(f"({j + 1}) {F1_KINDS[kind]}", fontsize=6.2, loc="left", pad=2, color="#272727")
        if j % 2 == 0:
            ax.set_ylabel("Flow (mm/day)", fontsize=6.0, labelpad=1)
            ax.annotate("ALERT" if j == 0 else "no alert", xy=(0, 0.5), xycoords="axes fraction", xytext=(-34, 0),
                        textcoords="offset points", rotation=90, fontsize=6.8, fontweight="bold", ha="center", va="center",
                        color=M.C["regime"] if j == 0 else "#4D4D4D")
        if j < 2:
            ax.annotate("flood within 3 days" if j == 0 else "no flood", xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 14),
                        textcoords="offset points", fontsize=6.8, fontweight="bold", ha="center", va="bottom", color="#272727")
        if j == 0:
            ax0 = ax
    head(ax0, "c", "Four evenings t: decision against outcome",
         "ALERT when the 3-day forecast (orange block) reaches the alert level (dashed)", lift=24)
    ys = [a_.get_position() for a_ in gal_axes]
    M.align_grid(fig, axa, axb, gal_axes, axd)                         # a|b over c|d: shared edges
    # d: level with c (top and bottom, so the headers align), as close to square as the width allows

    fig.legend(handles=[Line2D([], [], color=OBS_COL, lw=1.0, label="observed flow known at t"),
                        Line2D([], [], color="#B5B5B5", lw=1.0, label="observed flow after t (scoring only)"),
                        Patch(facecolor=LSTM_COL, alpha=0.35, edgecolor=LSTM_COL, lw=1.0,
                              label="forecast issued at t: highest flow expected in the next 3 days")],
               loc="lower left", bbox_to_anchor=(0.06, 0.005), ncol=3, fontsize=5.8, frameon=False, columnspacing=1.6,
               handlelength=1.6, handletextpad=0.4)
    M.save_pub(fig, FIG, "flood_F1_procedure" + ASUF)


def fig_risk(B, U, S, h, order):
    Ur = U[(U.scheme == REG) & (U.alpha == ALPHA)]
    Sr = S[(S.scheme == REG) & (S.alpha == ALPHA) & (S.audit != "ALL")].set_index("audit")
    fig = plt.figure(figsize=(M.DOUBLE, 5.6))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], width_ratios=[1.35, 1.0], hspace=0.4, wspace=0.28)
    ax = na_axes(fig, gs[0, 0], f"RegimeCRC: mean {TXT['short']}, 2007-2018 (α = {ALPHA})", "a")
    region_map(ax, h, Sr.mean_loss.to_dict())
    cax = ax.inset_axes([0.42, -0.12, 0.56, 0.035]); M.loss_colorbar(fig, cax, f"{TXT['loss']} (black tick: α)", ALPHA)

    ax = fig.add_subplot(gs[0, 1])
    x = Ur.loss.dropna()
    ax.hist(x, bins=np.linspace(0, 1, 26), color=M.C["regime"], alpha=0.8, edgecolor="white", linewidth=0.3)
    ax.axvline(ALPHA, color=M.C["alpha"], lw=0.8, ls="--")
    ax.text(0.97, 0.95, f"{len(Ur)} region-years\nmean {x.mean():.3f}; {(x > ALPHA).mean():.0%} > α\n"
            f"{int(Ur.trivial.sum())} with {TXT['end']}", transform=ax.transAxes, ha="right", va="top", fontsize=5.8)
    ax.set_xlabel(TXT["unit_loss"]); ax.set_ylabel("Region-years")
    M.mtitle(ax, "Risk over test units (dashed: α)"); M.label(ax, "b", x=-0.16)

    ax = fig.add_subplot(gs[1, 0])
    y = np.arange(len(order))
    ax.barh(y, Sr.loc[order, TXT["cost"]], height=0.6, color="#BDBDBD")
    for yy, r in zip(y, order):
        ax.text(np.nan_to_num(Sr.loc[r, TXT["cost"]]) + 0.01, yy, f"{Sr.loc[r, 'days']:.0f} days on alert per basin-year", fontsize=5.2,
                va="center", color=M.C["regime"])
    ax.set_yticks(y); ax.set_yticklabels([NAMES[r] for r in order], fontsize=5.6); ax.invert_yaxis(); ax.set_xlim(0, 1.4)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xlabel(TXT["cost_label"])
    M.mtitle(ax, f"Cost by region (west to east): {TXT['cost_label'].lower()} and days on alert"); M.label(ax, "c", x=-0.3)

    ax = fig.add_subplot(gs[1, 1])
    for reg in order:
        d = Ur[Ur.region == reg].sort_values("wy")
        col = SHOW.get(reg, "#9DB4CF")
        mm = d.m.replace(np.inf, 5.3).replace(0.0, 0.085)
        ax.plot(d.wy, mm, color=col, lw=1.1 if reg in SHOW else 0.6, marker="o", ms=1.6, alpha=1 if reg in SHOW else 0.6)
        if reg in SHOW:
            ax.text(d.wy.iloc[-1] + 0.3, mm.iloc[-1], NAMES[reg], color=col, fontsize=5.6, va="center")
    ax.set_yscale("log")
    if RISK == "far":
        ax.set_ylim(0.8, 6); ax.set_yticks([1, 2, 3, 5]); ax.axhline(5.3, color="#DDDDDD", lw=0.4)
        ax.text(2006.7, 5.45, TXT["end"], fontsize=5.4, color="#767676")
    else:
        ax.set_ylim(0.07, 2.5); ax.set_yticks([0.1, 0.2, 0.5, 1, 2]); ax.axhline(0.085, color="#DDDDDD", lw=0.4)
        ax.text(2006.7, 0.088, TXT["end"], fontsize=5.4, color="#767676", va="bottom")
    ax.set_yticklabels([f"{v:g}" for v in ax.get_yticks()])
    ax.set_xlim(2006.5, 2021.5); ax.set_xticks(range(2008, 2019, 2)); ax.set_xlabel("Water year"); ax.set_ylabel("Alert multiplier m")
    ax.yaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    M.mtitle(ax, "Cut-offs from earlier years only"); M.label(ax, "d", x=-0.16)
    M.save_pub(fig, FIG, "flood_F2_risk" + ASUF)


def fig_compare(B, U, S, h, order):
    fig = plt.figure(figsize=(M.DOUBLE, 6.2))
    sa, sb, cax, bottom = M.compare_layout(fig, top_ratio=0.95)
    vals = {}
    for spec, sch, head, letter in ((sa, GLOBAL, "Global CRC: one cut-off for North America", "a"),
                                    (sb, REG, "RegimeCRC: one cut-off per HydroBASINS region", "b")):
        Sx = S[(S.scheme == sch) & (S.alpha == ALPHA) & (S.audit != "ALL")].set_index("audit")
        vals[sch] = Sx
        ax = na_axes(fig, spec, f"{head}\nregions above α: {(Sx.mean_loss > ALPHA).sum()} of {len(Sx)}; worst {Sx.mean_loss.max():.2f}", letter)
        region_map(ax, h, Sx.mean_loss.to_dict(), fs=4.8)
    M.loss_colorbar(fig, cax, f"Mean {TXT['loss']} per region, 2007-2018 (black tick: α = {ALPHA})", ALPHA)
    PLUG = "Regional plug-in (HydroBASINS)"
    full = {k: S[(S.scheme == sch) & (S.alpha == ALPHA)].set_index("audit").reindex(["ALL"] + order) for k, sch in (("g", GLOBAL), ("r", REG), ("p", PLUG))}
    T = pd.DataFrame({"name": ["Pooled (all basins)"] + [NAMES[x] for x in order],
                      **{f"{k}_{q}": full[k][c].values for k in full for q, c in (("loss", "mean_loss"), ("lo", "ci_lo"), ("hi", "ci_hi"),
                                                                                    ("cost", TXT["f3_cost"]))},
                      "r_def": full["r"].deferred.values,
                      "r_note": [f"{int(t)} yr {TXT['end_short']}" if t else "" for t in full["r"].trivial.fillna(0).values]})
    T.to_csv(HERE / "compare_table.csv", index=False)                 # read by EXP-005/cross_compare.py
    if "table" in sys.argv[1:]:
        plt.close(fig); return
    w = full["g"].mean_loss.drop("ALL").idxmax()
    series = pd.DataFrame({k: U[(U.scheme == sch) & (U.alpha == ALPHA) & (U.region == w)].set_index("wy").loss
                           for k, sch in (("g", GLOBAL), ("r", REG), ("p", PLUG))}).rename_axis("t").reset_index()
    M.compare_panels(fig, bottom, T, series, NAMES[w], ALPHA, TXT["f3_cost_label"], "region-year units", time_label="Water year",
                     legend_loc=None, sep=1)
    for ax in fig.axes[-3:]:
        ax.tick_params(axis="y", labelsize=5.4)
    fig.text(0.5, 0.0, "Hollow markers: regional plug-in (mean past loss <= α, no CRC correction); Global CRC calibrates on one unit per "
             "water year (all basins pooled); intervals: year bootstrap.", ha="center", fontsize=5.6, color="#4D4D4D")
    M.save_pub(fig, FIG, "flood_F3_compare" + ASUF)


def fig_georegime_alpha(B, U, S):
    cells = pd.read_csv(HERE / f"georegime_cells{SFX}.csv"); cv = pd.read_csv(HERE / f"p_selection{SFX}.csv")
    fig = plt.figure(figsize=(M.DOUBLE, 5.6))
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.25, 1.0], hspace=0.42, wspace=0.42)
    p = cells.region.nunique()
    head = (f"GeoRegime regimes (p = {p}) from the 1994-1997 structure fold; {len(B)} basins" if p > 1 else
            "GeoRegime from the 1994-1997 structure fold selects p = 1 (no regimes):\nevery basin uses the Global cut-off")
    ax = na_axes(fig, gs[0, :2], head, "a")
    cols = ["#2F6DB0", "#C47B2B", "#5B8C5A", "#7B4F9E", "#B2182B", "#767676"] if p > 1 else ["#BDBDBD"]
    for k, (reg, d) in enumerate(cells.groupby("region")):
        for cx, cy in zip(d.cx, d.cy):
            ax.add_patch(Rectangle((cx * R.CELL_M, cy * R.CELL_M), R.CELL_M, R.CELL_M, transform=NA, facecolor=cols[k % 6],
                                   edgecolor="white", linewidth=0.2, alpha=0.85, zorder=2))
    ax.scatter(B.gauge_lon, B.gauge_lat, s=0.6, c="#272727", linewidths=0, transform=ccrs.PlateCarree(), zorder=4, alpha=0.5)
    ax.legend(handles=([Patch(facecolor=cols[k], label=f"regime {k + 1}") for k in range(p)] if p > 1 else
                       [Patch(facecolor=cols[0], label="structure-fold cells (>= 10 basin-years)")])
              + [Line2D([], [], marker="o", ls="none", ms=2, color="#272727", label="basins" + (" (off the cells: Global cut-off)" if p > 1 else ""))],
              loc="lower left", fontsize=5.4, frameon=True, framealpha=0.9, edgecolor="none")
    ax = fig.add_subplot(gs[0, 2])
    ax.errorbar(cv.p, cv.cv_mse, yerr=cv.se, color=M.C["regime"], marker="o", ms=3, lw=0.8, capsize=1.5)
    ax.set_xlabel("Number of regimes p"); ax.set_ylabel("CV error"); M.mtitle(ax, "Basin-blocked CV"); M.label(ax, "b", x=-0.3)
    lab = {GLOBAL: ("Global CRC", "#767676"), REG: ("HydroBASINS", M.C["regime"]),
           GEO: ("GeoRegime" + (" (p = 1: same as Global)" if p == 1 else ""), "#C47B2B")}
    for j, (what, ylabel, title, letter) in enumerate((("over", "Regions above α (of 17)", "Regional failures", "c"),
                                                         ("cost", TXT["cost_label"], "Cost", "d"))):
        ax = fig.add_subplot(GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, :], wspace=0.3)[j])
        for sch, (nm, col) in lab.items():
            d = S[(S.scheme == sch) & (S.audit != "ALL")]
            if what == "over":
                y = (d.mean_loss > d.alpha).groupby(d.alpha).sum()
            else:
                y = S[(S.scheme == sch) & (S.audit == "ALL")].set_index("alpha")[TXT["cost"]]
            ax.plot(y.index, y.values, color=col, marker="o", ms=3 if sch != GLOBAL else 4.5, lw=1.0 if sch != GLOBAL else 2.2,
                    ls="--" if sch == GEO else "-", label=nm, zorder=3 if sch == GEO else 2)
        ax.set_xticks([0.1, 0.2, 0.3, 0.5]); ax.set_xlabel(TXT["alpha_label"]); ax.set_ylabel(ylabel)
        if what == "cost":
            ref = S[(S.scheme.str.startswith("alert at")) & (S.audit == "ALL")][TXT["cost"]].iloc[0]
            ax.axhline(ref, color="#BDBDBD", lw=0.7, ls=":"); ax.text(0.5, ref + 0.01, "uncalibrated", fontsize=5.4, ha="right", color="#767676")
        else:
            ax.legend(fontsize=5.4, loc="lower right" if RISK == "miss" else "upper right")
        M.mtitle(ax, title); M.label(ax, letter, x=-0.3)
    M.save_pub(fig, FIG, "flood_C5_georegime_alpha")


def main():
    B, U, S, h, order = load()
    # 2026-10-13: the paper keeps F1 only; F2/F3 (and C5) are drawn with --all (earlier versions archived)
    if "compare" not in sys.argv[1:] and "table" not in sys.argv[1:]:
        P, T, AL, FA, MI, Rg, Rc, Ri = curves_by_region(B)
        fig_procedure(B, U, S, h, order, P, T, AL, FA, MI, Rg, Rc)
        if "--all" in sys.argv[1:]:
            fig_risk(B, U, S, h, order)
            if not ASUF:
                fig_georegime_alpha(B, U, S)
    if "--all" in sys.argv[1:] or "compare" in sys.argv[1:] or "table" in sys.argv[1:]:
        fig_compare(B, U, S, h, order)


if __name__ == "__main__":
    main()
