"""Earthquake method figure (REAL data, alpha 0.1): a the two NSHM regions coloured by their margin at the time of the
2016 Pawnee event, the national margin on the colour bar; b choosing the margin from earlier events (West, CEUS);
c two CEUS events, same intensity model, three rules: Mineral 2011 (GeoCRC defers) and Pawnee 2016 (GeoCRC certifies);
d the price of each alpha, both regions pooled: delivered risk (top) and cost (bottom; R6 F3 wording).
Inputs: run.load, figures.event_curves, ../units.csv, ../alpha_sweep.csv, ../eq_event_decisions.csv (eq_extract.py).
House standard 2026-10-28: Aptos, 9 pt headings, 7 pt labels, 6.5 pt floor at 180 mm."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from shapely.geometry import LineString, Point
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from any cwd
from eq_common import *
import figures as F

style()
b, A, U = F.load()
ev, C = F.event_curves(b)
units = pd.read_csv(EXP / "units.csv"); units = units[np.isclose(units.alpha.fillna(-1), ALPHA)]
EVS = [("se609212", "Mineral, Virginia, 23 Aug 2011"), ("us10006jxs", "Pawnee, Oklahoma, 3 Sep 2016")]
REF = "us10006jxs"
t0 = ev.time[REF]
lam_nat = {e: float(units[(units.event == e) & (units.scheme == "Global CRC")].lam.iloc[0]) for e, _ in EVS}
lam_geo = {e: float(units[(units.event == e) & (units.scheme == "RegimeCRC (NSHM)")].lam.iloc[0]) for e, _ in EVS}
past = (ev.time < t0).to_numpy()
lam_ref = {}
for reg in ("West", "CEUS"):
    Cs = C[past & (ev.region == reg).to_numpy()]
    infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
    lam_ref[reg] = float(R.GRID[np.argmax(infl <= ALPHA)])
assert abs(lam_ref["CEUS"] - lam_geo[REF]) < 1e-9

fig = plt.figure(figsize=(WIDTH_IN, 7.5))
G = fig.add_gridspec(2, 1, height_ratios=[0.80, 1.42], left=0.015, right=0.99, top=0.95, bottom=0.085, hspace=0.21)
r1 = G[0].subgridspec(1, 3, width_ratios=[1.0, 0.92, 0.80], wspace=0.26)
H = Heads(fig)

# a: the two regions coloured by their margin at the time of Pawnee
ax = fig.add_subplot(r1[0]); ax.set_axis_off(); ax.set_anchor("N")      # map under the heading, colour bar below it
d = regions(); d["lam"] = d.region.map(lam_ref)
nm = mpl.colors.Normalize(0.5, 3.0)
d.plot(ax=ax, column="lam", cmap=THR, norm=nm, edgecolor="white", linewidth=0.6)
for reg, col in REGC.items():
    d[d.region == reg].boundary.plot(ax=ax, color=col, linewidth=1.2)
    g_ = d[d.region == reg].geometry.iloc[0]
    c_ = g_.buffer(-170e3).representative_point() if reg == "West" else g_.representative_point()   # West: widest part
    if reg == "West":                                                  # centre the label across the region at that height
        x0, _, x1, _ = g_.bounds
        cut = g_.intersection(LineString([(x0, c_.y), (x1, c_.y)]))
        seg = max(getattr(cut, "geoms", [cut]), key=lambda s_: s_.length)
        c_ = Point(seg.centroid.x, c_.y)
    ax.text(c_.x, c_.y + (0 if reg == "West" else 350e3), f"{reg}\nλ = {lam_ref[reg]:.2f}", ha="center", va="center",
            fontsize=BODY_PT, fontweight="bold", color="white" if reg == "CEUS" else "#222", linespacing=1.1)
for k, (e, nm_) in enumerate(EVS):
    x, y = gpd.GeoSeries(gpd.points_from_xy([b[b.event == e].ev_lon.iloc[0]], [b[b.event == e].ev_lat.iloc[0]]),
                         crs=4326).to_crs(5070).iloc[0].coords[0]
    ax.plot(x, y, marker="o", ms=8.5, mfc="white", mec="#222", mew=0.8, zorder=6)
    ax.text(x, y, str(k + 1), fontsize=SMALL_PT, fontweight="bold", ha="center", va="center", zorder=7)
H.add(ax, "a", "Two regions, each with its own λ", y=1.06)   # explanations live in the caption
cax = ax.inset_axes([0.10, -0.12, 0.80, 0.04])
colorbar_with_tick(fig, cax, THR, nm, "margin λ (MMI)", lam_nat[REF], f"standard CRC: λ = {lam_nat[REF]:.2f}", ticks=[1, 2, 3])
for tx in cax.texts:                                                   # Aptos has no ▲: keep one font family
    tx.set_text(tx.get_text().replace("▲", "↑"))

# b: choosing the margin from earlier events
gb = r1[1].subgridspec(1, 2, wspace=0.10)
axs = [fig.add_subplot(gb[i]) for i in range(2)]
last_def = ev[ev.region == "CEUS"].iloc[NEED - 1].name                   # last CEUS event with fewer than NEED earlier ones
for i, reg in enumerate(("West", "CEUS")):
    a = axs[i]; col = REGC[reg]
    Cs = C[past & (ev.region == reg).to_numpy()]
    for c_ in Cs:
        a.plot(R.GRID, c_, color=col, lw=0.35, alpha=0.3, drawstyle="steps-post")
    infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
    a.plot(R.GRID, infl, color=col, lw=1.6)
    a.axhline(ALPHA, color=ALPHA_RED, lw=0.7, ls="--")
    a.axvline(lam_nat[REF], ymax=1 if i == 0 else 1 / 1.28, color="#777", lw=0.8, ls=":")   # West: up to its label
    a.scatter([lam_ref[reg]], [ALPHA], s=14, color=col, zorder=5)
    a.text(lam_ref[reg], ALPHA + 0.07, f"λ = {lam_ref[reg]:.2f}", color=col, fontsize=SMALL_PT, ha="center",
           fontweight="bold", zorder=6, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    a.set_xlim(0, 4); a.set_ylim(0, 1.28); a.set_xticks([0, 1, 2, 3, 4])      # headroom above 1 holds the CEUS note
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); a.spines["left"].set_bounds(0, 1)
    a.set_title(f"{reg}: {len(Cs)} earlier", fontsize=BODY_PT, color=col, fontweight="bold", pad=3)
    if i:
        a.set_yticklabels([])
    else:
        a.set_ylabel("share of places above issued")
axs[0].text(lam_nat[REF] + 0.12, 1.265, f"standard CRC\nλ = {lam_nat[REF]:.2f}", fontsize=SMALL_PT, color="#666", va="top",
            linespacing=1.15)
axs[0].set_xlabel("margin λ (MMI units)"); axs[0].xaxis.set_label_coords(1.05, -0.115)
H.add(axs[0], "b", "Choosing λ from earlier events", y=1.10)

# d: price of each alpha (design B): events of both regions that GeoCRC decides, pooled
sw = pd.read_csv(EXP / "alpha_sweep.csv"); sw = sw[sw.scheme == "RegimeCRC"].copy()
sw["n"] = sw.units - sw.deferred                                      # events the rule decides
pool = sw.groupby("alpha").apply(lambda g: pd.Series({"risk": np.average(g.mean_loss, weights=g.n),
                                                      "area": np.average(g.area6_mean_km2, weights=g.n) / 1e3}))
pool = pool[pool.index >= 0.1]                                          # same range as the other cases
gd = r1[2].subgridspec(2, 1, height_ratios=[0.10, 5.0], hspace=0.10)   # header row, then the two panels
hd = fig.add_subplot(gd[0]); hd.axis("off")
a1, a2 = price_panel(fig, gd[1], pool.index, pool.risk, pool.area, ALPHA, "share of places\nabove issued",
                     "area issued ≥ VI\n(1,000 km² per event)", cost_ticks=[1, 3, 10, 30],
                     risk_title="Delivered risk (both regions)", cost_title="Cost (both regions)", hspace=0.55)
H.add(hd, "d", "The price of each α", y=0.5)
k_ = f"{pool.risk.loc[ALPHA]:.2f}"
for tx in a1.texts:                       # the risk label at the main alpha sits on the x axis when the risk is small:
    if tx.get_text() == k_:               # put its baseline just above the axis, under the rising curve
        tx.xy = (ALPHA, 0); tx.set_position((6, 1.5)); tx.set_va("baseline")

# c: two CEUS events, same model, three rules
gc = G[1].subgridspec(5, 5, width_ratios=[0.56, 1.2, 0.64, 1.2, 0.64], height_ratios=[0.05, 0.40, 1, 1, 1],
                      wspace=0.13, hspace=0.50)
hc = fig.add_subplot(gc[0, :]); hc.axis("off")
H.add(hc, "c", "Two events, same intensity model, three rules", y=0.6)
items = [(Line2D([], [], color=KNOWN, lw=0.9, ls="--"), "intensity model (California IPE)"),
         (Line2D([], [], color=TICK, lw=1.3), "issued: model + λ"),
         (Line2D([], [], marker="o", ls="", color=LATER, ms=3), "felt report ≤ issued"),
         (Line2D([], [], marker="o", ls="", color=BAD, ms=3), "felt report > issued"),
         (Rectangle((0, 0), 1, 1, color=ZONE), "MMI ≥ VI (damage likely)"),
         (Rectangle((0, 0), 1, 1, color=DECIDE), "issued ≥ VI: inspect first")]
YLO = 0.0                                                               # bottom strip of each plot holds the decision bar
for j, (e, title) in enumerate(EVS):
    col0 = 1 + 2 * j
    eb = b[b.event == e].sort_values("dist_km")
    mag = float(eb.mag.iloc[0])
    hh = fig.add_subplot(gc[1, col0]); hh.set_xlim(0, 1); hh.set_ylim(0, 1); hh.axis("off")
    hh.text(0, 1.0, f"{j + 1}  {title}, M{mag:.1f} (CEUS)", fontsize=BODY_PT, fontweight="bold", va="bottom")
    n_c = int(units[(units.event == e) & (units.scheme == "RegimeCRC (NSHM)")].n_past.iloc[0])
    for i in range(n_c):
        hh.scatter(0.015 + i * 0.033, 0.22, s=6, color="#555", clip_on=False)
    hh.vlines(0.015 + (NEED - 0.5) * 0.033, 0.0, 0.44, color=BAD, lw=1.1)
    hh.text(0.015 + (NEED - 0.5) * 0.033, 0.50, f"{NEED} needed", fontsize=SMALL_PT, color=BAD, va="bottom", ha="center")
    oh = fig.add_subplot(gc[1, col0 + 1]); oh.axis("off")
    oh.text(0.0, 0.0, "outcome", fontsize=BODY_PT, fontweight="bold", color="#444", transform=oh.transAxes)
    dd = np.geomspace(5, 1200, 200)
    model = R.ipe(np.full_like(dd, mag), dd, "California")
    for r, rule in enumerate(RULES):
        lam = {0: 0.0, 1: lam_nat[e], 2: lam_geo[e]}[r]
        ax = fig.add_subplot(gc[r + 2, col0])
        ax.set_xscale("log"); ax.set_xlim(8, 1200); ax.set_ylim(YLO, 9.5)
        ax.axhspan(6, 9.5, color=ZONE, lw=0, zorder=0)
        ax.set_yticks([2, 4, 6, 8]); ax.tick_params(length=2)
        ax.set_xticks([10, 100, 1000]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xticklabels(["10", "100", "1000"] if r == 2 else [])
        if r == 2:
            ax.set_xlabel("distance from epicentre (km)", labelpad=1.5)
        if j == 0 and r == 1:
            ax.set_ylabel("intensity (MMI)", labelpad=2)
        o = fig.add_subplot(gc[r + 2, col0 + 1]); o.axis("off")
        if np.isfinite(lam):
            issued = eb.mmi_ipe + lam
            under = (eb.cdi > issued).to_numpy()
            ax.scatter(eb.dist_km[~under], eb.cdi[~under], s=1.5, color=LATER, lw=0, zorder=2, rasterized=True)
            ax.scatter(eb.dist_km[under], eb.cdi[under], s=1.8, color=BAD, lw=0, zorder=2, rasterized=True)
            ax.plot(dd, model, color=KNOWN, lw=0.9, ls="--", zorder=3)   # dashed = model prediction
            ax.plot(dd, model + lam, color=TICK, lw=1.3, zorder=4)
            rr = dd[model + lam >= 6]
            if len(rr):
                ax.add_patch(Rectangle((8, YLO + 0.2), rr.max() - 8, 0.8, color=DECIDE, lw=0, zorder=5))
                ax.text(8.7, YLO + 1.15, f"inspect < {rr.max():.0f} km", fontsize=SMALL_PT, color=DECIDE,
                        va="bottom", zorder=6, fontweight="bold")          # above the bar, clear of the curves
            hi = (eb.cdi >= 6).to_numpy(); got = int((hi & (issued >= 6).to_numpy()).sum())
            loss = under.mean()
            good = loss <= ALPHA
            o.text(0.0, 0.5, f"{loss:.0%} above issued {'✓' if good else '×'}\n{got} of {int(hi.sum())} VI+ places\nissued VI",
                   color=OK if good else BAD, fontsize=SMALL_PT, fontweight="bold", va="center", transform=o.transAxes,
                   linespacing=1.2)
            ttl = rule.split(" (")[0] if r == 0 else f"{rule.split(' (')[0]}, λ = {lam:.2f}"
        else:
            ax.scatter(eb.dist_km, eb.cdi, s=1.5, color=LATER, lw=0, zorder=2, rasterized=True)
            ax.add_patch(Rectangle((8, YLO), 1192, 9.5 - YLO, facecolor="none", edgecolor=HOLD, hatch="////", lw=0,
                                   alpha=0.55, zorder=3))
            ax.text(60, 5.0, "DEFER: no automatic map;\nwait for felt reports", fontsize=BODY_PT, fontweight="bold",
                    color=HOLD, ha="center", va="center", zorder=6, linespacing=1.15,
                    bbox=dict(facecolor="white", edgecolor=HOLD, lw=0.5, pad=1.5))
            o.text(0.0, 0.5, "deferred ✓\nno false assurance\nissued", color=OK, fontsize=SMALL_PT, fontweight="bold",
                   va="center", transform=o.transAxes, linespacing=1.2)
            ttl = f"{rule.split(' (')[0]}: only {n_c} earlier CEUS events"
        ax.set_title(ttl, fontsize=BODY_PT, loc="left", pad=2, fontweight="bold", color=GEO_BLUE if r == 2 else "#444")
for r, rule in enumerate(RULES):
    t = fig.add_subplot(gc[r + 2, 0]); t.axis("off")
    lab = {0: "No calibration\n(California\nmodel as is)", 1: "Standard CRC\n(one margin for\nboth regions)",
           2: "GeoCRC\n(one margin\nper region)"}[r]                     # RULES, wrapped to the column
    t.text(0.0, 0.5, lab, fontsize=BODY_PT, fontweight="bold", va="center", color=GEO_BLUE if r == 2 else "#444",
           transform=t.transAxes, linespacing=1.15)
fig.legend([i[0] for i in items], [i[1] for i in items], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.6, columnspacing=2.0, labelspacing=0.4)

H.share("a", "b", "d")
H.align({"a": [H.h["a"][0]], "b": [axs[0]], "c": [hc], "d": [a1, a2]}, [("a", "c")])
fig.savefig(OUT / "fig_earthquake-method.png", dpi=600); fig.savefig(OUT / "fig_earthquake-method.pdf", dpi=600)
print(lam_ref, lam_nat, lam_geo)
