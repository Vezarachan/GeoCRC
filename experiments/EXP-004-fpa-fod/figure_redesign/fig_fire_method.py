"""Wildfire method figure (REAL data, R2 model, alpha 0.25): a GACCs coloured by their cut-off p* in the example year, the
national p* on the colour bar; b choosing p* from earlier years (lowest, median and highest GACC that year); c one fire
at discovery, same predicted probability, three rules; d the price of each alpha (risk delivered and cost, all areas).
Inputs: fig_extract_*.csv (fire_extract.py), ../units.csv, ../alpha_sweep.csv.
House standard (2026-10-28): 180 mm wide, Aptos, headings 9 pt, body 7 pt, nothing below 6.5 pt."""
import matplotlib as mpl, matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.transforms import offset_copy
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
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]

fig = plt.figure(figsize=(WIDTH_IN, 7.3))
G = fig.add_gridspec(2, 1, height_ratios=[0.80, 1.20], left=0.02, right=0.985, top=0.945, bottom=0.056, hspace=0.21)
r1 = G[0].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.10)
r2 = G[1].subgridspec(1, 2, width_ratios=[1.5, 0.85], wspace=0.12)
H = Heads(fig)

# a: GACCs coloured by their cut-off in YEAR
ax = fig.add_subplot(r1[0]); ax.set_axis_off()
d = g.merge(pg.rename("p").reset_index(), on="gacc")
nm = mpl.colors.LogNorm(0.01, 0.05)
d.plot(ax=ax, column="p", cmap=THR, norm=nm, edgecolor="white", linewidth=0.5)
ax.set_aspect("equal", adjustable="box"); ax.set_anchor("N")   # box hugs the map: the key sits right below it
for k, col in SHOW.items():                                 # outlined in the area colour of b, and named
    d[d.gacc == k].boundary.plot(ax=ax, color=col, linewidth=1.3)
    c_ = d[d.gacc == k].geometry.iloc[0].representative_point()
    if k != ex.gacc:
        ax.text(c_.x, c_.y + (150e3 if k == "RMCC" else 0), NAMES[k], fontsize=SMALL_PT, fontweight="bold", color="#222",
                ha="center", va="center", zorder=6, path_effects=HALO)
x, y = gpd.GeoSeries(gpd.points_from_xy([ex.lon], [ex.lat]), crs=4326).to_crs(5070).iloc[0].coords[0]
ax.plot(x, y, marker="*", ms=8, mfc="white", mec="#222", mew=0.7, zorder=6)
ax.annotate(f"{NAMES[ex.gacc]}\n{ex['name']} fire (c)", (x, y), xytext=(-4, -8), textcoords="offset points", fontsize=SMALL_PT,
            color="#222", ha="left", va="top", fontweight="bold", linespacing=1.15, path_effects=HALO, zorder=7)
H.add(ax, "a", "9 areas, each with its own cut-off", y=1.07)   # explanations live in the caption
cax = ax.inset_axes([0.04, -0.17, 0.46, 0.055])
cb = colorbar_with_tick(fig, cax, THR, nm, "cut-off (smaller = flags more fires)", ticks=[0.01, 0.02, 0.05], fmt="{:g}")
cb.ax.axvline(pnat, color=BAD, lw=1.2)                      # the single cut-off of standard CRC (red tick)
below = offset_copy(cb.ax.get_xaxis_transform(), fig=fig, y=-17, units="points")
cb.ax.plot([pnat], [0], marker="^", ms=4.2, color=BAD, transform=below, clip_on=False)   # marker, not a glyph: Aptos only
cb.ax.text(pnat, 0, f"standard CRC: {pnat:.3f}", color=BAD, fontsize=SMALL_PT, ha="left", va="center",
           transform=offset_copy(cb.ax.get_xaxis_transform(), fig=fig, x=5, y=-17, units="points"))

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
    a.text(pk, ALPHA + 0.05, f"{pk:.3f}", color=col, fontsize=SMALL_PT, ha="center", fontweight="bold", zorder=6,
           bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    a.set_xscale("log"); a.set_xlim(2e-3, 0.3); a.set_ylim(0, 1)
    a.set_xticks([0.003, 0.01, 0.03, 0.1]); a.set_xticklabels(["0.003", "0.01", "0.03", "0.1"])
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set_title(NAMES[k], fontsize=BODY_PT, color=col, fontweight="bold", pad=3)
    if i:
        a.set_yticklabels([])
    else:
        a.set_ylabel("share of large fires not flagged")
axs[1].set_xlabel("cut-off   (← more flags  |  fewer flags →)")
axs[0].text(pnat / 1.1, 0.98, f"standard CRC\n{pnat:.3f}", fontsize=SMALL_PT, color="#666", va="top", ha="right", linespacing=1.1,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
H.add(axs[0], "b", "Choosing the cut-off from the area's earlier years", y=1.11)

# c: one fire at discovery, same prediction, three rules
PMIN, PMAX = 3e-3, 1.0
rules = [(RULES[0], float(ex.p_default), False), (RULES[1], float(ex.p_nat), False), (RULES[2], float(ex.p_geo), True)]
gc = r2[0].subgridspec(5, 3, width_ratios=[1.40, 1.05, 0.50], height_ratios=[0.12, 1.55, 1, 1, 1], wspace=0.10, hspace=0.75)
hc = fig.add_subplot(gc[0, :]); hc.axis("off")
H.add(hc, "c", "One fire at discovery, same prediction, three rules", y=0.13)
k = fig.add_subplot(gc[1, 0]); k.axis("off")
items = [(Line2D([], [], marker="o", ls="", mfc="white", mec=KNOWN, mew=1.0, ms=4.5), "predicted probability of ≥ 100 ac"),
         (Line2D([], [], marker="|", ls="", color=TICK, ms=8, mew=1.5), "cut-off of the rule"),
         (Line2D([], [], marker="D", ls="", color=LATER, ms=3.5), "final size (known only later)"),
         (Rectangle((0, 0), 1, 1, color=ZONE), "large fire (≥ 100 acres)")]
k.legend([i[0] for i in items], [i[1] for i in items], loc="upper left", fontsize=BODY_PT, handlelength=1.1, borderaxespad=0,
         labelspacing=0.3, bbox_to_anchor=(0, 1.0))
ax = fig.add_subplot(gc[1, 1])                                        # what happened: final size, known only later
ax.set_xscale("log"); ax.set_xlim(0.1, 1e6); ax.set_ylim(0, 1); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.add_patch(Rectangle((100, 0), 1e6, 1, color=ZONE, lw=0, zorder=0))
ax.text(150, 0.90, "large fire", color=ZONE_TXT, fontsize=SMALL_PT, va="top")
ax.scatter([ex.size_ac], [0.45], marker="D", s=14, color=LATER, zorder=3)
ax.text(ex.size_ac / 1.8, 0.45, f"{ex.size_ac:,.0f} ac", fontsize=SMALL_PT, color="#555", ha="right", va="center")
ax.set_xticks([1, 100, 1e4, 1e6]); ax.set_xticklabels(["1", "100", "10⁴", "10⁶"]); ax.tick_params(length=2)
ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax.set_title("final size (acres)", fontsize=BODY_PT, loc="left", pad=3, fontweight="bold")
oh = fig.add_subplot(gc[1, 2]); oh.axis("off")
oh.text(0.0, -0.02, "outcome", fontsize=BODY_PT, fontweight="bold", color="#444", va="top", transform=oh.transAxes)
for r, (name, cut, geo) in enumerate(rules, start=1):
    flag = ex.p >= cut
    gg = fig.add_subplot(gc[r + 1, 0]); gg.set_xscale("log"); gg.set_xlim(PMIN, PMAX); gg.set_ylim(-1, 1)
    gg.add_patch(Rectangle((cut, -0.45), PMAX - cut, 0.9, color="#E4ECF5", lw=0, zorder=0))
    gg.hlines(0, PMIN, PMAX, color="#D0D0D0", lw=2.0, zorder=1); gg.vlines(cut, -0.7, 0.7, color=TICK, lw=1.4, zorder=3)
    gg.scatter([ex.p], [0], s=18, zorder=5, **FORECAST)
    gg.set_yticks([]); gg.spines["left"].set_visible(False); gg.set_xticks([0.01, 0.1, 1])
    gg.xaxis.set_minor_locator(mpl.ticker.NullLocator()); gg.tick_params(axis="x", length=2)
    if r < 3:
        gg.set_xticklabels([])
    else:
        gg.set_xticklabels(["0.01", "0.1", "1"]); gg.set_xlabel("predicted probability (log)", labelpad=1.5)
    gg.set_title(name if r == 1 else f"{name}, {cut:.3f}", fontsize=BODY_PT, loc="left", pad=2, fontweight="bold",
                 color=GEO_BLUE if geo else "#444")
    a = fig.add_subplot(gc[r + 1, 1]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.axis("off")
    if flag:
        a.add_patch(Rectangle((0.03, 0.12), 0.94, 0.76, color=DECIDE, lw=0))
        a.text(0.5, 0.5, "FLAG: escalate initial attack", color="white", fontsize=BODY_PT, fontweight="bold", va="center", ha="center")
    else:
        a.text(0.5, 0.5, "not flagged", color=LATER, fontsize=BODY_PT, va="center", ha="center")
    o = fig.add_subplot(gc[r + 1, 2]); o.axis("off")
    o.text(0.0, 0.5, "flagged ✓" if flag else "missed ×", color=OK if flag else BAD, fontsize=BODY_PT, fontweight="bold",
           va="center", transform=o.transAxes)

# d: the price of each alpha: alpha on x; the risk delivered under the diagonal promise, and the cost (R6 F3: text's terms)
A, s_ = sweep()
pr = A[(A.scheme == "RegimeCRC") & (A.alpha >= 0.1)].set_index("alpha")
gd = r2[1].subgridspec(2, 1, height_ratios=[0.15, 5.0], hspace=0.10)   # header row as in c, then the two panels
hd = fig.add_subplot(gd[0]); hd.axis("off")
a1, a2 = price_panel(fig, gd[1], pr.index, pr.pooled, pr.cost, ALPHA, "share of large fires\nnot flagged",
                     "share of small\nfires flagged", log_cost=False, risk_title="Delivered risk (all areas)",
                     cost_title="Cost (all areas)", hspace=0.38)
a2.set_ylim(0, 0.85)
H.add(hd, "d", "The price of each tolerance α", y=0.5)

H.share("a", "b"); H.share("c", "d")
H.align({"a": [H.h["a"][0]], "b": [axs[0]], "c": [hc], "d": [a1, a2]}, [("a", "c")])
fig.savefig(OUT / "fig_wildfire-method.png", dpi=300); fig.savefig(OUT / "fig_wildfire-method.pdf")
