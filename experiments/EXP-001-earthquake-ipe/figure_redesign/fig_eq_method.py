"""Earthquake method figure (REAL data, alpha 0.1): a the two NSHM regions coloured by their margin at the time of the
2016 Pawnee event, the national margin on the colour bar; b choosing the margin from earlier events (West, CEUS);
c two CEUS events, same intensity model, three rules: Mineral 2011 (GeoCRC defers) and Pawnee 2016 (GeoCRC certifies);
d the price of each alpha per region. Inputs: run.load, figures.event_curves, ../units.csv, ../alpha_sweep.csv,
../eq_event_decisions.csv (eq_extract.py)."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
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
npast_nat = {e: int(units[(units.event == e) & (units.scheme == "Global CRC")].n_past.iloc[0]) for e, _ in EVS}
lam_geo = {e: float(units[(units.event == e) & (units.scheme == "RegimeCRC (NSHM)")].lam.iloc[0]) for e, _ in EVS}
past = (ev.time < t0).to_numpy()
lam_ref = {}
for reg in ("West", "CEUS"):
    Cs = C[past & (ev.region == reg).to_numpy()]
    infl = (Cs.sum(0) + 1) / (len(Cs) + 1)
    lam_ref[reg] = float(R.GRID[np.argmax(infl <= ALPHA)])
assert abs(lam_ref["CEUS"] - lam_geo[REF]) < 1e-9

fig = plt.figure(figsize=(WIDTH_IN, 7.0))
G = fig.add_gridspec(2, 1, height_ratios=[0.80, 1.30], left=0.02, right=0.985, top=0.94, bottom=0.06, hspace=0.26)
r1 = G[0].subgridspec(1, 3, width_ratios=[0.98, 0.86, 0.78], wspace=0.22)
H = Heads(fig)

# a: the two regions coloured by their margin at the time of Pawnee
ax = fig.add_subplot(r1[0]); ax.set_axis_off()
d = regions(); d["lam"] = d.region.map(lam_ref)
nm = mpl.colors.Normalize(0.5, 3.0)
d.plot(ax=ax, column="lam", cmap=THR, norm=nm, edgecolor="white", linewidth=0.6)
for reg, col in REGC.items():
    d[d.region == reg].boundary.plot(ax=ax, color=col, linewidth=1.2)
    c_ = d[d.region == reg].geometry.iloc[0].representative_point()
    ax.text(c_.x, c_.y + (0 if reg == "West" else 350e3), f"{reg}\nλ = {lam_ref[reg]:.2f}", ha="center", va="center", fontsize=5.8,
            fontweight="bold", color="white" if reg == "CEUS" else "#222", linespacing=1.1)
for k, (e, nm_) in enumerate(EVS):
    x, y = gpd.GeoSeries(gpd.points_from_xy([ev.loc[e, "time"] and b[b.event == e].ev_lon.iloc[0]],
                                            [b[b.event == e].ev_lat.iloc[0]]), crs=4326).to_crs(5070).iloc[0].coords[0]
    ax.plot(x, y, marker="o", ms=7, mfc="white", mec="#222", mew=0.8, zorder=6)
    ax.text(x, y, str(k + 1), fontsize=5.2, fontweight="bold", ha="center", va="center", zorder=7)
H.add(ax, "a", "Two regions, each with its own λ", y=1.06)   # explanations live in the caption
cax = ax.inset_axes([0.25, -0.13, 0.70, 0.035])
colorbar_with_tick(fig, cax, THR, nm, "margin λ (MMI; larger = more places issued VI)", lam_nat[REF],
                   f"standard CRC: λ = {lam_nat[REF]:.2f}", ticks=[1, 2, 3], size=6.0)

# b: choosing the margin from earlier events
gb = r1[1].subgridspec(1, 2, wspace=0.12)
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
    a.axvline(lam_nat[REF], color="#777", lw=0.8, ls=":")
    a.scatter([lam_ref[reg]], [ALPHA], s=14, color=col, zorder=5)
    a.text(lam_ref[reg], ALPHA + 0.06, f"λ = {lam_ref[reg]:.2f}", color=col, fontsize=5.6, ha="center", fontweight="bold", zorder=6,
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    a.set_xlim(0, 4); a.set_ylim(0, 1); a.tick_params(labelsize=5.4)
    a.set_title(f"{reg}: {len(Cs)} earlier", fontsize=6.2, color=col, fontweight="bold", pad=2)
    if i:
        a.set_yticklabels([])
        a.text(0.97, 0.55, f"until {ev.time[last_def]:%b %Y}:\n< {NEED} earlier\nevents → DEFER",
               transform=a.transAxes, fontsize=5.2, color=HOLD, ha="right", va="center", fontweight="bold",
               bbox=dict(boxstyle="square,pad=0.25", fc="white", ec=HOLD, lw=0.5))
    else:
        a.set_ylabel("share of places above issued", fontsize=5.8)
axs[0].text(lam_nat[REF] + 0.08, 0.95, f"standard CRC\nλ = {lam_nat[REF]:.2f}", fontsize=5.0, color="#666", va="top")
fig.text(0.5, 0, "")
axs[0].set_xlabel("margin λ (MMI units)", fontsize=5.8); axs[0].xaxis.set_label_coords(1.06, -0.13)
H.add(axs[0], "b", "Choosing λ from earlier events", y=1.09)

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
                     risk_title="Delivered risk (both regions)", cost_title="Budget used (both regions)", hspace=0.45)
H.add(hd, "d", "The price of each α", y=0.5)

# c: two CEUS events, same model, three rules
gc = G[1].subgridspec(5, 5, width_ratios=[1.0, 1.2, 0.6, 1.2, 0.6], height_ratios=[0.12, 0.55, 1, 1, 1],
                      wspace=0.16, hspace=0.55)
hc = fig.add_subplot(gc[0, :]); hc.axis("off")
H.add(hc, "c", "Two events, same intensity model, three rules", y=0.6)
k = fig.add_subplot(gc[1:3, 0]); k.axis("off")
items = [(Line2D([], [], color=KNOWN, lw=0.9, ls="--"), "intensity model (California IPE)"),
         (Line2D([], [], color=TICK, lw=1.3), "issued: model + λ"),
         (Line2D([], [], marker="o", ls="", color=LATER, ms=3), "felt report ≤ issued"),
         (Line2D([], [], marker="o", ls="", color=BAD, ms=3), "felt report > issued"),
         (Rectangle((0, 0), 1, 1, color=ZONE), "MMI ≥ VI (damage likely)"),
         (Rectangle((0, 0), 1, 1, color=DECIDE), "issued ≥ VI: inspect first")]
k.legend([i[0] for i in items], [i[1] for i in items], loc="upper left", fontsize=6.4, handlelength=1.1, borderaxespad=0,
         labelspacing=0.35, bbox_to_anchor=(0, 0.95))
for j, (e, title) in enumerate(EVS):
    col0 = 1 + 2 * j
    eb = b[b.event == e].sort_values("dist_km")
    mag = float(eb.mag.iloc[0])
    hh = fig.add_subplot(gc[1, col0]); hh.set_xlim(0, 1); hh.set_ylim(0, 1); hh.axis("off")
    hh.text(0, 1.25, f"{j + 1}  {title}, M{mag:.1f} (CEUS)", fontsize=6.0, fontweight="bold", va="bottom")
    n_c = int(lam_geo[e] == lam_geo[e]) and int(units[(units.event == e) & (units.scheme == "RegimeCRC (NSHM)")].n_past.iloc[0])
    n_c = int(units[(units.event == e) & (units.scheme == "RegimeCRC (NSHM)")].n_past.iloc[0])
    for i in range(n_c):
        hh.scatter(0.015 + i * 0.033, 0.62, s=5, color="#555", clip_on=False)
    hh.vlines(0.015 + (NEED - 0.5) * 0.033, 0.48, 0.80, color=BAD, lw=1.1)
    hh.text(0.015 + (NEED - 0.5) * 0.033, 0.84, f"{NEED} needed", fontsize=5.0, color=BAD, va="bottom", ha="center")
    oh = fig.add_subplot(gc[1, col0 + 1]); oh.axis("off")
    oh.text(0.0, 0.0, "outcome", fontsize=5.8, fontweight="bold", color="#444", transform=oh.transAxes)
    dd = np.geomspace(5, 1200, 200)
    model = R.ipe(np.full_like(dd, mag), dd, "California")
    for r, rule in enumerate(RULES):
        lam = {0: 0.0, 1: lam_nat[e], 2: lam_geo[e]}[r]
        ax = fig.add_subplot(gc[r + 2, col0])
        ax.set_xscale("log"); ax.set_xlim(8, 1200); ax.set_ylim(1, 9.5)
        ax.axhspan(6, 9.5, color=ZONE, lw=0, zorder=0)
        ax.set_yticks([2, 4, 6, 8]); ax.tick_params(labelsize=5.0, length=2)
        ax.set_xticks([10, 100, 1000]); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xticklabels(["10", "100", "1000"] if r == 2 else [])
        if r == 2:
            ax.set_xlabel("distance from epicentre (km)", fontsize=5.4, labelpad=1)
        if j == 0 and r == 1:
            ax.set_ylabel("intensity (MMI)", fontsize=5.6, labelpad=1)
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
                ax.add_patch(Rectangle((8, 1.05), rr.max() - 8, 0.55, color=DECIDE, lw=0, zorder=5))
                ax.text(rr.max() * 1.1, 1.32, f"inspect < {rr.max():.0f} km", fontsize=5.0, color=DECIDE, va="center", zorder=6,
                        fontweight="bold")
            hi = (eb.cdi >= 6).to_numpy(); got = int((hi & (issued >= 6).to_numpy()).sum())
            loss = under.mean()
            good = loss <= ALPHA
            o.text(0.0, 0.5, f"{loss:.0%} above issued {'✓' if good else '✗'}\nVI+ places issued VI:\n{got} of {int(hi.sum())}",
                   color=OK if good else BAD, fontsize=5.5, fontweight="bold", va="center", transform=o.transAxes, linespacing=1.2)
            ttl = rule if r == 0 else f"{rule.split(' (')[0]}, λ = {lam:.2f}"
        else:
            ax.scatter(eb.dist_km, eb.cdi, s=1.5, color=LATER, lw=0, zorder=2, rasterized=True)
            ax.add_patch(Rectangle((8, 1), 1192, 8.5, facecolor="none", edgecolor=HOLD, hatch="////", lw=0, alpha=0.55, zorder=3))
            ax.text(60, 5.3, "DEFER: no automatic map;\nwait for felt reports", fontsize=5.4, fontweight="bold", color=HOLD,
                    ha="center", va="center", zorder=6, bbox=dict(facecolor="white", edgecolor=HOLD, lw=0.5, pad=1.2))
            o.text(0.0, 0.5, "deferred ✓\nno false assurance\nissued", color=OK, fontsize=5.5, fontweight="bold", va="center",
                   transform=o.transAxes, linespacing=1.2)
            ttl = f"{rule.split(' (')[0]}: only {n_c} earlier CEUS events"
        ax.set_title(ttl, fontsize=5.6, loc="left", pad=1.5, fontweight="bold", color=GEO_BLUE if r == 2 else "#444")
for r, rule in enumerate(RULES):
    t = fig.add_subplot(gc[r + 2, 0]); t.axis("off")
    t.text(0.0, 0.5, rule.replace(" (", "\n("), fontsize=5.9, fontweight="bold", va="center", color=GEO_BLUE if r == 2 else "#444",
           transform=t.transAxes, linespacing=1.15)

H.share("a", "b", "d")
H.align({"a": [H.h["a"][0]], "b": [axs[0]], "c": [hc], "d": [a1, a2]}, [("a", "c")])
fig.savefig(OUT / "eq_method.png", dpi=300); fig.savefig(OUT / "eq_method.pdf")
print(lam_ref, lam_nat, lam_geo)
