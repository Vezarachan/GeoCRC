"""Wildfire results figure (REAL data, R2 model, alpha 0.25, 2015-2024): a-b 2 x 3 GACC maps of the share of large fires
not flagged and the true share of small fires flagged, for the three rules; c per-GACC dot plot of both, all GACCs on top;
an open red ring marks a GACC significantly above alpha under that rule (one-sided t test, Holm; R6 F1).
House standard (2026-10-28): 180 mm wide, Aptos, headings 9 pt, body 7 pt, nothing below 6.5 pt."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from fire_common import *
from matplotlib.transforms import offset_copy

style()
g = gaccs(); v = per_gacc(); HOLM = above_alpha_gaccs()
NMISS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)
NCOST = mpl.colors.Normalize(0, 0.9)
fig = plt.figure(figsize=(WIDTH_IN, 7.0))
G = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.92], left=0.02, right=0.985, top=0.975, bottom=0.115, hspace=0.17)
gm = G[0].subgridspec(3, 5, width_ratios=[0.40, 1, 1, 1, 0.27], height_ratios=[0.15, 1, 1], wspace=0.03, hspace=0.22)
for j, rule in enumerate(RULES):
    t = fig.add_subplot(gm[0, j + 1]); t.axis("off")
    t.text(0.5, 0.0, rule.replace(" (", "\n("), ha="center", va="bottom", fontsize=BODY_PT, fontweight="bold",
           color=GEO_BLUE if j == 2 else "#333", transform=t.transAxes, linespacing=1.1)
    dm = g.merge(v[v.rule == rule], on="gacc")
    allr = v[(v.rule == rule) & (v.gacc == "ALL")].iloc[0]
    for i, (col, cmap, norm, fmt) in enumerate((("miss", DIV, NMISS, "{:.2f}"), ("cost", SEQ, NCOST, "{:.2f}"))):
        ax = fig.add_subplot(gm[i + 1, j + 1]); ax.set_axis_off()
        dm.plot(ax=ax, column=col, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.45)
        ax.text(0.5, -0.03, "all areas: " + fmt.format(allr[col]), transform=ax.transAxes, fontsize=SMALL_PT, color="#333",
                ha="center", va="top")
for i, (L, lab) in enumerate((("a", "Large fires\nnot flagged"), ("b", "Small fires\nflagged"))):
    t = fig.add_subplot(gm[i + 1, 0]); t.axis("off")
    t.text(0.0, 0.5, L, fontproperties=head_font(True), va="center", transform=t.transAxes)
    t.text(0.0, 0.5, lab, fontproperties=head_font(False), va="center", linespacing=1.15,
           transform=offset_copy(t.transAxes, fig=fig, x=head_dx(), units="points"))
for i, (cmap, norm, lab, ext, ticks) in enumerate(((DIV, NMISS, f"share not flagged\n(α = {ALPHA})", "max", [0, 0.1, 0.25, 0.5, 0.7]),
                                                    (SEQ, NCOST, "share of small\nfires flagged", "neither", [0, 0.3, 0.6, 0.9]))):
    cax = fig.add_subplot(gm[i + 1, 4]); pos = cax.get_position()
    cax.set_position([pos.x0 + 0.002, pos.y0 + 0.012, 0.011, pos.height - 0.024])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend=ext)
    cb.set_ticks(ticks); cb.set_ticklabels([f"{t:g}" for t in ticks]); cb.ax.tick_params(labelsize=SMALL_PT, length=2)
    cb.set_label(lab, fontsize=BODY_PT, linespacing=1.1)

# c: per-GACC dot plot; open red ring = significantly above alpha (Holm) under that rule
t = v[v.gacc != "ALL"].pivot(index="gacc", columns="rule")
t = t.sort_values(("miss", RULES[1]), ascending=True)
pooled = v[v.gacc == "ALL"].set_index("rule")
gd = G[1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.06)
a1, a2 = fig.add_subplot(gd[0]), fig.add_subplot(gd[1])
pos = a1.get_position(); a1.set_position([pos.x0 + 0.115, pos.y0, pos.width - 0.115, pos.height])
y = np.arange(len(t)); ytop = len(t) + 0.9
ST = {r: RULE_MARK[KEY[r]] for r in RULES}
RING = dict(marker="o", ms=7.6, mfc="none", mec=ALPHA_RED, mew=0.9, ls="")
for ax, col in ((a1, "miss"), (a2, "cost")):
    for i in y:
        ax.plot([t[(col, RULES[1])].iloc[i], t[(col, RULES[2])].iloc[i]], [i, i], color="#D5D5D5", lw=1.0, zorder=1)
    ax.plot([pooled.loc[RULES[1], col], pooled.loc[RULES[2], col]], [ytop, ytop], color="#D5D5D5", lw=1.0, zorder=1)
    for rule, st in ST.items():
        ax.plot(t[(col, rule)], y, ls="", zorder=3, **st)
        ax.plot([pooled.loc[rule, col]], [ytop], ls="", zorder=3, **st)
    ax.axhline(len(t) + 0.2, color="#CCCCCC", lw=0.5)
    ax.set_ylim(-0.7, ytop + 0.7)
    for i in y[::2]:
        ax.axhspan(i - 0.5, i + 0.5, color="#F7F7F7", lw=0, zorder=0)
for rule in RULES:                                          # rings on the misses only: the test is on that share
    on = np.array([k in HOLM[rule] for k in t.index])
    a1.plot(t[("miss", rule)].to_numpy()[on], y[on], zorder=4, clip_on=False, **RING)
a1.axvline(ALPHA, color=ALPHA_RED, lw=0.8, ls="--", zorder=2)
a1.text(ALPHA + 0.01, ytop + 0.55, f"α = {ALPHA}", color=ALPHA_RED, fontsize=SMALL_PT, va="bottom")
a1.set_yticks(list(y) + [ytop]); a1.set_yticklabels([NAMES[k] for k in t.index] + ["All areas"])
a1.get_yticklabels()[-1].set_fontweight("bold")
a1.set_xlim(0, 1.03); a1.set_xlabel("share of large fires (≥ 100 ac) not flagged at discovery")
a2.set_xlim(0, 1.0); a2.set_yticks([]); a2.spines["left"].set_visible(False)
a2.set_xlabel("share of small fires flagged")
bb = a1.get_position()
fig.text(0.02, bb.y1 + 0.014, "c", fontproperties=head_font(True), va="bottom")
fig.text(0.02, bb.y1 + 0.014, f"Each area, {YEAR0}–{YEAR1}: misses (left) and their cost (right)", fontproperties=head_font(False),
         va="bottom", transform=offset_copy(fig.transFigure, fig=fig, x=head_dx(), units="points"))
# key: row 1 the three rules, row 2 the ring (legend fills columns first: 2 + 1 + 1 entries)
hs = [Line2D([], [], ls="", **ST[RULES[0]]), Line2D([], [], **RING), Line2D([], [], ls="", **ST[RULES[1]]),
      Line2D([], [], ls="", **ST[RULES[2]])]
fig.legend(hs, [RULES[0], "significantly above α (Holm)", RULES[1], RULES[2]], loc="lower center", ncol=3,
           fontsize=BODY_PT, bbox_to_anchor=(0.52, 0.0), handletextpad=0.4, columnspacing=1.6, labelspacing=0.5)
fig.savefig(OUT / "fig_wildfire-results.png", dpi=300); fig.savefig(OUT / "fig_wildfire-results.pdf")
print(v.pivot(index="gacc", columns="rule", values=["miss", "cost"]).round(3).to_string())
print({r: sorted(s) for r, s in HOLM.items()})
