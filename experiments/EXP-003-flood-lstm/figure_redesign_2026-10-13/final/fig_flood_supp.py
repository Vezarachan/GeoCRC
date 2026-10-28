"""Flood supplementary figure (REAL data): a regional m over water years; b is the promise kept (pooled share not
warned against alpha); c regions significantly above alpha (Holm); d cost against alpha. Rules: one national CRC,
regional plug-in (regional threshold without the CRC correction), GeoCRC."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from common import *
OUT, EXP, SHP, CUR = paths()
sys.path.insert(0, os.path.join(EXP, "..", "..", "src"))
from regimecrc.figstyle import head_font, head_dx, BODY_PT, SMALL_PT
from matplotlib.transforms import offset_copy
style()
u = pd.read_csv(f"{EXP}/units.csv"); u["region"] = u.region.astype(str)
sw = pd.read_csv(f"{EXP}/alpha_sweep.csv")
SHOW = {"7030049270": ("Rio Grande", "#C37A29"), "7030047060": ("Mississippi-Missouri", "#A262B6"),   # as in the method figure
        "7030073620": ("Great Basin", "#18A67B")}
PLUG = "#5AA0D8"
SCH = {"Global CRC": (RULES[1], dict(color=NAT_GREY, marker="s", ms=3.4, lw=1.1)),
       "Regional plug-in": ("Regional plug-in (no CRC correction)", dict(color=PLUG, marker="^", ms=3.6, lw=1.1,
                                                                         mfc="white")),
       "RegimeCRC": ("GeoCRC (one λ per region)", dict(color=GEO_BLUE, marker="o", ms=3.6, lw=1.4))}
rows = []
for (s, al), g in sw[sw.scheme.isin(SCH) & (sw.alpha >= 0.1)].groupby(["scheme", "alpha"]):
    rows.append((s, al, g.mean_loss.mean(), g.cost.mean(), int((g.p_t_holm < 0.05).sum()),
                 int((g.mean_loss > al).sum())))
A = pd.DataFrame(rows, columns=["scheme", "alpha", "pooled", "days", "n_holm", "n_point"])

fig, axs = plt.subplots(1, 4, figsize=(7.09, 2.65), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.065, right=0.99, top=0.845, bottom=0.255, wspace=0.50)
XA = "tolerance α"                                         # the text's term (R6 F3)
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]


def head(ax, L, t):
    """Panel header in the style of Figures 1 and 2 (bold Aptos letter, regular Aptos title)."""
    ax.text(-0.22, 1.07, L, transform=ax.transAxes, fontproperties=head_font(True), va="bottom")
    ax.text(-0.22, 1.07, t, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(), units="points"),
            fontproperties=head_font(False), va="bottom")


# a: m over water years (direct labels; light grey = the other regions, see the caption)
ax = axs[0]
r = u[(u.scheme == "RegimeCRC (HydroBASINS)") & (u.alpha == ALPHA) & (u.wy >= 2007)]
for reg, g in r.groupby("region"):                         # GeoCRC m per region: three named regions in colour
    on = reg in SHOW
    ax.plot(g.wy, g.m, color=SHOW[reg][1] if on else "#D5D5D5", lw=1.3 if on else 0.6, zorder=3 if on else 1)
    if on:
        below = SHOW[reg][0].startswith("Mississippi")  # the national dashed line sits just above it
        ax.text(2017.9, g.m.iloc[-1] + (-0.02 if below else 0.02), SHOW[reg][0], fontsize=SMALL_PT, color="#222",
                va="top" if below else "bottom", ha="right", zorder=6, path_effects=HALO)
gl = u[(u.scheme == "Global CRC") & (u.alpha == ALPHA) & (u.wy >= 2007)].groupby("wy").m.first()
ax.plot(gl.index, gl.values, color=NAT_GREY, lw=1.4, ls="--", zorder=4)
ax.text(2017.9, gl.iloc[-1] + 0.02, "standard CRC", fontsize=SMALL_PT, color="#555", va="bottom", ha="right", zorder=6,
        path_effects=HALO)
ax.set_xlim(2007, 2018); ax.set_ylim(0, 1.05); ax.set_xticks([2007, 2010, 2013, 2016])
ax.set_ylabel("alert multiplier λ", fontsize=BODY_PT); ax.set_xlabel("water year", fontsize=BODY_PT)
ax.tick_params(labelsize=SMALL_PT)
head(ax, "a", "λ over time")

# b: promise kept (pooled)
ax = axs[1]
ax.plot([0.08, 0.52], [0.08, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
ax.text(0.30, 0.335, "risk = α", color=ALPHA_RED, fontsize=SMALL_PT, ha="center", va="bottom", rotation=45,
        rotation_mode="anchor", transform_rotates_text=True)
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.pooled, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel(XA, fontsize=BODY_PT); ax.set_ylabel("share not warned,\nall regions", fontsize=BODY_PT)
ax.tick_params(labelsize=SMALL_PT); head(ax, "b", "All regions")

# c: regions significantly above alpha
ax = axs[2]
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.n_holm, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(-0.3, 4.3); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel(XA, fontsize=BODY_PT); ax.set_ylabel("regions significantly\nabove α (of 17)", fontsize=BODY_PT)
ax.text(0.51, 0.22, "GeoCRC and\nregional plug-in", fontsize=SMALL_PT, color=GEO_BLUE, ha="right", va="bottom",
        linespacing=1.1)
ax.tick_params(labelsize=SMALL_PT); head(ax, "c", "Regions above α")

# d: cost
ax = axs[3]
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.days, **st)
ax.set_yscale("log"); ax.set_ylim(3, 250); ax.set_yticks([3, 10, 30, 100]); ax.set_yticklabels(["3", "10", "30", "100"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlim(0.08, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel(XA, fontsize=BODY_PT); ax.set_ylabel("alert days per basin-year", fontsize=BODY_PT)
ax.tick_params(labelsize=SMALL_PT); head(ax, "d", "The cost")
h = [Line2D([], [], **st) for _, st in SCH.values()]
fig.legend(h, [lab for lab, _ in SCH.values()], loc="lower center", ncol=3, fontsize=SMALL_PT,
           bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=2.2)
fig.savefig(f"{OUT}/figS_flood-tolerance.png", dpi=300); fig.savefig(f"{OUT}/figS_flood-tolerance.pdf")
print(A.round(3).to_string())
