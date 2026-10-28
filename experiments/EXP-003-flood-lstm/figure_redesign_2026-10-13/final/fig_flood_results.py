"""Flood results figure (REAL data): a-b maps of misses and alert days for three rules; c per-region dot plot, with
the regions significantly above alpha (one-sided t test, Holm across regions, per rule) ringed in red (R6 F1)."""
import sys
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
OUT, EXP, SHP, CUR = paths()
sys.path.insert(0, os.path.join(EXP, "..", "..", "src"))
from regimecrc import above_alpha_test
from regimecrc.figstyle import head_font, head_dx, BODY_PT, SMALL_PT
from matplotlib.transforms import offset_copy
style()
u, sw, h = load(EXP, SHP)
v, pooled = per_region(u)
study = h[h.region.isin(v.region.unique())]

# R6 F1: regions significantly above alpha, per rule (same units as per_region; NaN losses are dropped by the test)
SIG = {}
for s, rule in SCHEME.items():
    d = u[(u.scheme == s) & ((u.alpha == ALPHA) | u.alpha.isna()) & (u.wy >= 2007)]
    tt = above_alpha_test(d, "region", ALPHA)
    SIG[rule] = set(tt.region[tt.p_t_holm < 0.05])
    print(f"{rule}: {len(SIG[rule])} of {len(tt)} above alpha (Holm):", sorted(NAMES[r] for r in SIG[rule]))

fig = plt.figure(figsize=(7.09, 7.4))
G = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], left=0.02, right=0.98, top=0.965, bottom=0.075, hspace=0.19)
gm = G[0].subgridspec(3, 5, width_ratios=[0.42, 1, 1, 1, 0.17], height_ratios=[0.16, 1, 1], wspace=0.02, hspace=0.16)
for j, rule in enumerate(RULES):
    t = fig.add_subplot(gm[0, j + 1]); t.axis("off")
    t.text(0.5, 0.25, rule.replace(" (", "\n("), ha="center", va="bottom", fontsize=BODY_PT, fontweight="bold",
           linespacing=1.1, color=GEO_BLUE if j == 2 else "#333", transform=t.transAxes)
    dm = study.merge(v[v.rule == rule], on="region")
    for i, (col, cmap, norm, fmt) in enumerate((("miss", DIV, NMISS, "{:.2f}"), ("days", SEQ, NDAYS, "{:.0f}"))):
        ax = fig.add_subplot(gm[i + 1, j + 1]); basemap(ax, h, study)
        dm.plot(ax=ax, column=col, cmap=cmap, norm=norm, edgecolor="white", linewidth=0.45)
        ax.text(0.5, -0.01, "all regions: " + fmt.format(pooled.loc[rule, col]), transform=ax.transAxes,
                fontsize=SMALL_PT, color="#333", ha="center", va="top")
for i, (L, lab) in enumerate((("a", "Floods\nnot warned"), ("b", "Days\non alert"))):
    t = fig.add_subplot(gm[i + 1, 0]); t.axis("off")
    t.text(0.0, 0.5, L, fontproperties=head_font(True), va="center", transform=t.transAxes)
    t.text(0.0, 0.5, lab, fontproperties=head_font(False), va="center", linespacing=1.15,
           transform=offset_copy(t.transAxes, fig=fig, x=head_dx(), units="points"))
for i, (cmap, norm, lab, ext, ticks) in enumerate(((DIV, NMISS, f"share not warned (α = {ALPHA})", "max",
                                                     [0, 0.1, 0.2, 0.3, 0.5, 0.7]),
                                                    (SEQ, NDAYS, "alert days per basin-year", "neither",
                                                     [1, 3, 10, 30, 60]))):
    cax = fig.add_subplot(gm[i + 1, 4]); pos = cax.get_position()
    cax.set_position([pos.x0 + 0.004, pos.y0 + 0.012, 0.011, pos.height - 0.024])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend=ext)
    cb.set_ticks(ticks); cb.set_ticklabels([str(t) for t in ticks]); cb.ax.tick_params(labelsize=SMALL_PT, length=2)
    cb.ax.minorticks_off()
    cb.set_label(lab, fontsize=BODY_PT, labelpad=3)

# c: per-region dot plot
t = v.pivot(index="region", columns="rule")
t = t.sort_values(("miss", RULES[1]), ascending=True)
labels = [NAMES[r] for r in t.index]
gd = G[1].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.06)
a1, a2 = fig.add_subplot(gd[0]), fig.add_subplot(gd[1])
LW = 0.155                                                 # room for the region names (6.5 pt) left of panel c
pos = a1.get_position(); a1.set_position([pos.x0 + LW, pos.y0, pos.width - LW, pos.height])
y = np.arange(len(t)); ytop = len(t) + 0.9
ST = {RULES[0]: dict(marker="o", mfc="white", mec=NONE_GREY, ms=3.6, mew=0.8),
      RULES[1]: dict(marker="s", mfc=NAT_GREY, mec=NAT_GREY, ms=3.3),
      RULES[2]: dict(marker="o", mfc=GEO_BLUE, mec=GEO_BLUE, ms=4.0)}
RING = dict(marker="o", ms=7.6, mfc="none", mec=ALPHA_RED, mew=0.8)    # significantly above alpha (Holm)
for ax, col in ((a1, "miss"), (a2, "days")):
    for i in y:
        ax.plot([t[(col, RULES[1])].iloc[i], t[(col, RULES[2])].iloc[i]], [i, i], color="#D5D5D5", lw=1.0, zorder=1)
    ax.plot([pooled.loc[RULES[1], col], pooled.loc[RULES[2], col]], [ytop, ytop], color="#D5D5D5", lw=1.0, zorder=1)
    for rule, st in ST.items():
        ax.plot(t[(col, rule)], y, ls="", zorder=3, **st)
        ax.plot([pooled.loc[rule, col]], [ytop], ls="", zorder=3, **st)
    ax.axhline(len(t) + 0.2, color="#CCCCCC", lw=0.5)
    ax.set_ylim(-0.7, ytop + 0.7); ax.tick_params(labelsize=SMALL_PT)
    for i in y[::2]:
        ax.axhspan(i - 0.5, i + 0.5, color="#F7F7F7", lw=0, zorder=0)
for rule in RULES:                                         # rings on the miss panel only (the test is on the misses)
    on = [k for k, r in enumerate(t.index) if r in SIG[rule]]
    if on:
        a1.plot(t[("miss", rule)].iloc[on], y[on], ls="", zorder=4, **RING)
a1.axvline(ALPHA, color=ALPHA_RED, lw=0.8, ls="--", zorder=2)
a1.text(ALPHA + 0.012, ytop, f"α = {ALPHA}", color=ALPHA_RED, fontsize=SMALL_PT, va="center")
a1.set_yticks(list(y) + [ytop]); a1.set_yticklabels(labels + ["All regions"], fontsize=SMALL_PT)
a1.get_yticklabels()[-1].set_fontweight("bold")
a1.set_xlim(0, 0.92); a1.set_xlabel("share of floods not warned 1–3 days ahead", fontsize=BODY_PT)
a2.set_xscale("log"); a2.set_xlim(0.7, 80); a2.set_yticks([]); a2.spines["left"].set_visible(False)
a2.set_xticks([1, 3, 10, 30]); a2.set_xticklabels(["1", "3", "10", "30"])
a2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
a2.set_xlabel("days on alert per basin-year", fontsize=BODY_PT)
bb = a1.get_position()
fig.text(0.02, bb.y1 + 0.014, "c", fontproperties=head_font(True), va="bottom")
fig.text(0.02, bb.y1 + 0.014, "Each region, 2007–2018: misses (left) and their cost (right)", fontproperties=head_font(False),
         va="bottom", transform=offset_copy(fig.transFigure, fig=fig, x=head_dx(), units="points"))
h_ = [Line2D([], [], ls="", **st) for st in ST.values()] + [Line2D([], [], ls="", **RING)]
fig.legend(h_, RULES + ["significantly above α (Holm)"], loc="lower center", ncol=4, fontsize=SMALL_PT,
           bbox_to_anchor=(0.5, -0.004), handletextpad=0.3, handlelength=1.2, columnspacing=1.3)
fig.savefig(f"{OUT}/fig_flood-results.png", dpi=300); fig.savefig(f"{OUT}/fig_flood-results.pdf")
