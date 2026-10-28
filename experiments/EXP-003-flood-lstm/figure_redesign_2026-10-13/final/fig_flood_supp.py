"""Flood supplementary figure (REAL data): a regional m over water years; b is the promise kept (pooled share not
warned against alpha); c regions significantly above alpha (Holm); d cost against alpha. Rules: one national CRC,
regional plug-in (regional threshold without the CRC correction), GeoCRC."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import *
OUT, EXP, SHP, CUR = paths()
sys.path.insert(0, os.path.join(EXP, "..", "..", "src"))
from regimecrc.figstyle import head_font, head_dx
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

fig, axs = plt.subplots(1, 4, figsize=(7.09, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.30, wspace=0.42)


def head(ax, L, t):
    """Panel header in the style of Figures 1 and 2 (bold Aptos letter, regular Aptos title)."""
    from matplotlib.transforms import offset_copy
    ax.text(-0.18, 1.06, L, transform=ax.transAxes, fontproperties=head_font(True), va="bottom")
    ax.text(-0.18, 1.06, t, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(), units="points"),
            fontproperties=head_font(False), va="bottom")


# a: m over water years
ax = axs[0]
r = u[(u.scheme == "RegimeCRC (HydroBASINS)") & (u.alpha == ALPHA) & (u.wy >= 2007)]
for reg, g in r.groupby("region"):                         # GeoCRC m per region: three named regions in blue
    on = reg in SHOW
    ax.plot(g.wy, g.m, color=SHOW[reg][1] if on else "#D5D5D5", lw=1.3 if on else 0.6, zorder=3 if on else 1)
    if on:
        below = SHOW[reg][0].startswith("Mississippi")  # the national dashed line sits just above it
        ax.text(2017.9, g.m.iloc[-1] + (-0.015 if below else 0.015), SHOW[reg][0], fontsize=5.2, color="#222",
                va="top" if below else "bottom", ha="right")
gl = u[(u.scheme == "Global CRC") & (u.alpha == ALPHA) & (u.wy >= 2007)].groupby("wy").m.first()
ax.plot(gl.index, gl.values, color=NAT_GREY, lw=1.4, ls="--", zorder=4)
ax.set_xlim(2007, 2018); ax.set_ylim(0, 1.05); ax.set_xticks([2007, 2010, 2013, 2016])
ax.set_ylabel("alert multiplier λ", fontsize=6); ax.set_xlabel("water year", fontsize=6); ax.tick_params(labelsize=5.6)
head(ax, "a", "λ over time")
hl = [Line2D([], [], color="#D5D5D5", lw=0.8, label="GeoCRC, other regions"),
      Line2D([], [], color=NAT_GREY, lw=1.4, ls="--", label="standard CRC λ")]
ax.legend(handles=hl, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=0.8,
          handlelength=1.6)

# b: promise kept (pooled)
ax = axs[1]
ax.plot([0.08, 0.52], [0.08, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
ax.text(0.47, 0.52, "risk = α", color=ALPHA_RED, fontsize=5.4, ha="right", rotation=38)
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.pooled, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("share not warned, all regions", fontsize=6)
ax.tick_params(labelsize=5.6); head(ax, "b", "All regions")

# c: regions significantly above alpha
ax = axs[2]
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.n_holm, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(-0.3, 4); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("regions significantly above α (of 17)", fontsize=6)
ax.text(0.37, 0.35, "GeoCRC and regional plug-in:\n0 at every \u03b1", fontsize=5.4, color=GEO_BLUE, ha="center")
ax.tick_params(labelsize=5.6); head(ax, "c", "Regions above α")

# d: cost
ax = axs[3]
for s, (lab, st) in SCH.items():
    d = A[A.scheme == s]; ax.plot(d.alpha, d.days, **st)
ax.set_yscale("log"); ax.set_ylim(3, 250); ax.set_yticks([3, 10, 30, 100]); ax.set_yticklabels(["3", "10", "30", "100"])
ax.set_xlim(0.08, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("alert days per basin-year", fontsize=6)
ax.tick_params(labelsize=5.6); head(ax, "d", "The cost")
h = [Line2D([], [], **st) for _, st in SCH.values()]
fig.legend(h, [lab for lab, _ in SCH.values()], loc="lower center", ncol=3, fontsize=5.8,
           bbox_to_anchor=(0.64, 0.0), columnspacing=1.4)
fig.savefig(f"{OUT}/flood_supp.png", dpi=300); fig.savefig(f"{OUT}/flood_supp.pdf")
print(A.round(3).to_string())
