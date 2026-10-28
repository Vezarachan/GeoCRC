"""Wildfire method figure (REAL data, R2 model, alpha 0.25): a GACCs coloured by their cut-off p* in the example year, the
national p* on the colour bar; b choosing p* from earlier years (lowest, median and highest GACC that year); c one fire
at discovery, same predicted probability, three rules; d the price of each alpha. Inputs: fig_extract_*.csv
(fire_extract.py), ../units.csv, ../alpha_sweep.csv."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from fire_common import *

style()
ex = pd.read_csv(HERE / "fig_extract_example.csv").iloc[0]
cv = pd.read_csv(HERE / "fig_extract_curves.csv")
YEAR = int(ex.year)
u = units()
U_all = pd.read_csv(EXP / "units.csv"); U_all = U_all[np.isclose(U_all.alpha, ALPHA)]
pg = U_all[(U_all.scheme == "RegimeCRC (GACC)") & (U_all.FIRE_YEAR == YEAR)].set_index("gacc").lam.rsub(1)
pnat = float(1 - U_all[(U_all.scheme == "Global CRC") & (U_all.FIRE_YEAR == YEAR)].lam.iloc[0])
order = pg.sort_values().index
SHOW = dict(zip((order[0], order[len(order) // 2], order[-1]), REGION_COLS))
g = gaccs()

fig = plt.figure(figsize=(WIDTH_IN, 6.5))           # same grid as the flood method figure
G = fig.add_gridspec(2, 1, height_ratios=[0.74, 1.14], left=0.02, right=0.985, top=0.935, bottom=0.05, hspace=0.28)
r1 = G[0].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.08)
r2 = G[1].subgridspec(1, 2, width_ratios=[1.5, 0.85], wspace=0.10)
H = Heads(fig)

# a: GACCs coloured by their cut-off in YEAR
ax = fig.add_subplot(r1[0]); ax.set_axis_off()
d = g.merge(pg.rename("p").reset_index(), on="gacc")
nm = mpl.colors.LogNorm(0.01, 0.05)
d.plot(ax=ax, column="p", cmap=THR, norm=nm, edgecolor="white", linewidth=0.5)
ax.set_aspect("equal", adjustable="datalim"); ax.set_anchor("S")
import matplotlib.patheffects as pe
for k, col in SHOW.items():                                 # outlined in the area colour of b, and named
    d[d.gacc == k].boundary.plot(ax=ax, color=col, linewidth=1.3)
    c_ = d[d.gacc == k].geometry.iloc[0].representative_point()
    if k != ex.gacc:
        ax.text(c_.x, c_.y + (150e3 if k == "RMCC" else 0), NAMES[k], fontsize=5.6, fontweight="bold", color="#222", ha="center", va="center", zorder=6,
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
x, y = gpd.GeoSeries(gpd.points_from_xy([ex.lon], [ex.lat]), crs=4326).to_crs(5070).iloc[0].coords[0]
ax.plot(x, y, marker="*", ms=8, mfc="white", mec="#222", mew=0.7, zorder=6)
ax.annotate(f"{NAMES[ex.gacc]}\n{ex['name']} fire (c)", (x, y), xytext=(-4, -8), textcoords="offset points", fontsize=5.6,
            color="#222", ha="left", va="top", fontweight="bold", linespacing=1.15,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
H.add(ax, "a", "9 areas, each with its own cut-off", y=1.07)   # explanations live in the caption
cax = ax.inset_axes([0.47, -0.10, 0.40, 0.03])
colorbar_with_tick(fig, cax, THR, nm, "cut-off (smaller = flags more fires)", pnat, f"standard CRC: {pnat:.3f}",
                   ticks=[0.01, 0.02, 0.05], fmt="{:g}", size=6.0)

# b: choosing the cut-off from earlier years
gb = r1[1].subgridspec(1, 3, wspace=0.12)
axs = [fig.add_subplot(gb[i]) for i in range(3)]
for i, (k, col) in enumerate(SHOW.items()):
    a = axs[i]; past = cv[(cv.unit == k) & (cv.year < YEAR)]
    for _, gg in past.groupby("year"):
        a.plot(gg.pstar, gg.loss, color=col, lw=0.4, alpha=0.35, drawstyle="steps-post")
    n = past.year.nunique()
    corr = past.groupby("pstar").loss.sum().add(1).div(n + 1)
    a.plot(corr.index, corr.values, color=col, lw=1.6)
    a.axhline(ALPHA, color=ALPHA_RED, lw=0.7, ls="--")
    a.axvline(pnat, color="#777", lw=0.8, ls=":")
    pk = pg[k]; a.scatter([pk], [ALPHA], s=14, color=col, zorder=5)
    a.text(pk, ALPHA + 0.05, f"{pk:.3f}", color=col, fontsize=5.6, ha="center", fontweight="bold", zorder=6,
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    a.set_xscale("log"); a.set_xlim(2e-3, 0.3); a.set_ylim(0, 1)
    a.set_xticks([0.003, 0.01, 0.03, 0.1]); a.set_xticklabels(["0.003", "0.01", "0.03", "0.1"]); a.tick_params(labelsize=5.2)
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set_title(NAMES[k], fontsize=6.2, color=col, fontweight="bold", pad=2)
    if i:
        a.set_yticklabels([])
    else:
        a.set_ylabel("share of large fires not flagged", fontsize=5.8)
axs[1].set_xlabel("cut-off   (← more flags  |  fewer flags →)", fontsize=5.8)
axs[0].text(pnat / 1.08, 0.97, f"standard CRC\n{pnat:.3f}", fontsize=5.0, color="#666", va="top", ha="right",
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
H.add(axs[0], "b", "Choosing the cut-off from the area's earlier years", y=1.11)

# c: one fire at discovery, same prediction, three rules
PMIN, PMAX = 3e-3, 1.0
rules = [(RULES[0], float(ex.p_default), False), (RULES[1], float(ex.p_nat), False), (RULES[2], float(ex.p_geo), True)]
gc = r2[0].subgridspec(5, 3, width_ratios=[1.35, 1.1, 0.55], height_ratios=[0.12, 1.5, 1, 1, 1], wspace=0.10, hspace=0.62)
hc = fig.add_subplot(gc[0, :]); hc.axis("off")
H.add(hc, "c", "One fire at discovery, same prediction, three rules", y=0.13)
k = fig.add_subplot(gc[1, 0]); k.axis("off")
items = [(Line2D([], [], marker="o", ls="", mfc="white", mec=KNOWN, mew=1.0, ms=4.5), "predicted probability of ≥ 100 ac"),
         (Line2D([], [], marker="|", ls="", color=TICK, ms=8, mew=1.5), "cut-off of the rule"),
         (Line2D([], [], marker="D", ls="", color=LATER, ms=3.5), "final size (known only later)"),
         (Rectangle((0, 0), 1, 1, color=ZONE), "large fire (≥ 100 acres)")]
k.legend([i[0] for i in items], [i[1] for i in items], loc="upper left", fontsize=6.4, handlelength=1.1, borderaxespad=0,
         labelspacing=0.3, bbox_to_anchor=(0, 1.0))
k.text(0.0, 0.0, "FLAG if probability ≥ cut-off", fontsize=5.7, fontweight="bold", transform=k.transAxes)
ax = fig.add_subplot(gc[1, 1])                                        # what happened: final size, known only later
ax.set_xscale("log"); ax.set_xlim(0.1, 1e6); ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.add_patch(Rectangle((100, 0), 1e6, 1, color=ZONE, lw=0, zorder=0))
ax.text(150, 0.88, "large fire", color=ZONE_TXT, fontsize=5.2, va="top")
ax.scatter([ex.size_ac], [0.45], marker="D", s=14, color=LATER, zorder=3)
ax.text(ex.size_ac / 1.6, 0.45, f"{ex.size_ac:,.0f} ac", fontsize=5.2, color="#555", ha="right", va="center")
ax.set_xticks([1, 100, 1e4, 1e6]); ax.set_xticklabels(["1", "100", "10⁴", "10⁶"]); ax.tick_params(labelsize=5.2)
ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.set_title("final size (acres)", fontsize=5.9, loc="left", pad=1.5, fontweight="bold")
oh = fig.add_subplot(gc[1, 2]); oh.axis("off")
oh.text(0.0, 0.0, "outcome", fontsize=5.8, fontweight="bold", color="#444", transform=oh.transAxes)
for r, (name, cut, geo) in enumerate(rules, start=1):
    flag = ex.p >= cut
    gg = fig.add_subplot(gc[r + 1, 0]); gg.set_xscale("log"); gg.set_xlim(PMIN, PMAX); gg.set_ylim(-1, 1)
    gg.add_patch(Rectangle((cut, -0.45), PMAX - cut, 0.9, color="#E4ECF5", lw=0, zorder=0))
    gg.hlines(0, PMIN, PMAX, color="#D0D0D0", lw=2.0, zorder=1); gg.vlines(cut, -0.7, 0.7, color=TICK, lw=1.4, zorder=3)
    gg.scatter([ex.p], [0], s=18, zorder=5, **FORECAST)
    gg.set_yticks([]); gg.spines["left"].set_visible(False); gg.set_xticks([0.01, 0.1, 1])
    gg.xaxis.set_minor_locator(mpl.ticker.NullLocator()); gg.tick_params(axis="x", labelsize=5.0, length=2)
    if r < 3:
        gg.set_xticklabels([])
    else:
        gg.set_xticklabels(["0.01", "0.1", "1"]); gg.set_xlabel("predicted probability (log)", fontsize=5.2, labelpad=1)
    gg.set_title(name if r == 1 else f"{name}, {cut:.3f}", fontsize=5.7, loc="left", pad=1, fontweight="bold",
                 color=GEO_BLUE if geo else "#444")
    a = fig.add_subplot(gc[r + 1, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    if flag:
        a.add_patch(Rectangle((0.05, 0.2), 0.9, 0.6, color=DECIDE, lw=0))
        a.text(0.5, 0.5, "FLAG: escalate initial attack", color="white", fontsize=5.6, fontweight="bold", va="center", ha="center")
    else:
        a.text(0.5, 0.5, "not flagged", color=LATER, fontsize=5.6, va="center", ha="center")
    o = fig.add_subplot(gc[r + 1, 2]); o.axis("off")
    o.text(0.0, 0.5, "flagged ✓" if flag else "missed ✗", color=OK if flag else BAD, fontsize=6.0, fontweight="bold",
           va="center", transform=o.transAxes)

# d: the price of each alpha: alpha on x; delivered risk under the diagonal promise, and the budget used
A, s_ = sweep()
pr = A[(A.scheme == "RegimeCRC") & (A.alpha >= 0.1)].set_index("alpha")
gd = r2[1].subgridspec(2, 1, height_ratios=[0.15, 5.0], hspace=0.10)   # header row as in c, then the two panels
hd = fig.add_subplot(gd[0]); hd.axis("off")
a1, a2 = price_panel(fig, gd[1], pr.index, pr.pooled, pr.cost, ALPHA, "share of large fires\nnot flagged",
                     "share of small\nfires flagged", log_cost=False, risk_title="Delivered risk (all areas)",
                     cost_title="Budget used (all areas)")
a2.set_ylim(0, 0.85)
H.add(hd, "d", "The price of each tolerance α", y=0.5)

H.share("a", "b"); H.share("c", "d")
H.align({"a": [H.h["a"][0]], "b": [axs[0]], "c": [hc], "d": [a1, a2]}, [("a", "c")])
fig.savefig(OUT / "fire_method.png", dpi=300); fig.savefig(OUT / "fire_method.pdf")
