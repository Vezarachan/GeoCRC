"""Wildfire supplementary figure (REAL data, R2 model): a each GACC's cut-off over the scored years at alpha 0.25 with the
national cut-off; b pooled share of large fires not flagged against alpha; c GACCs significantly above alpha (Holm);
d share of small fires flagged against alpha (x label "tolerance α"). Rules: one national CRC, regional plug-in, GeoCRC.
House standard (2026-10-28): 180 mm wide, Aptos, headings 9 pt, body 7 pt, nothing below 6.5 pt."""
import matplotlib as mpl, matplotlib.pyplot as plt
import matplotlib.patheffects
from matplotlib.lines import Line2D
from fire_common import *

style()
A, s = sweep()
u = pd.read_csv(EXP / "units.csv"); u = u[np.isclose(u.alpha, ALPHA) & (u.FIRE_YEAR >= YEAR0)]
pg = u[(u.scheme == "RegimeCRC (GACC)") & (u.audit == u.gacc)]
ex_year = int(pd.read_csv(HERE / "fig_extract_example.csv").year.iloc[0])
order = pg[pg.FIRE_YEAR == ex_year].set_index("gacc").lam.rsub(1).sort_values().index
SHOW = dict(zip((order[0], order[len(order) // 2], order[-1]), REGION_COLS))   # as in the method figure
SCH = {"Global CRC": (RULES[1], dict(RULE_MARK["national"], lw=1.1)),
       "Regional plug-in": ("Regional plug-in (no CRC correction)", dict(RULE_MARK["plugin"], lw=1.1)),
       "RegimeCRC": (RULES[2], dict(RULE_MARK["geo"], lw=1.4))}
A = A[A.scheme.isin(SCH) & (A.alpha >= 0.1)]
fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.65), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.075, right=0.99, top=0.905, bottom=0.295, wspace=0.50)
LEG_Y = 0.135                                               # one top line for both keys


def head(ax, L, t):
    """Panel header in the style of Figures 1 and 2 (bold Aptos letter, regular Aptos title)."""
    from matplotlib.transforms import offset_copy
    ax.text(-0.18, 1.06, L, transform=ax.transAxes, fontproperties=head_font(True), va="bottom")
    ax.text(-0.18, 1.06, t, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(), units="points"),
            fontproperties=head_font(False), va="bottom")


ax = axs[0]
for k, gg in pg.groupby("gacc"):                            # GeoCRC cut-off per area: three named areas in blue
    on = k in SHOW
    ax.plot(gg.FIRE_YEAR, 1 - gg.lam, color=SHOW[k] if on else "#D5D5D5", lw=1.3 if on else 0.6, zorder=3 if on else 1)
    if on:
        below = NAMES[k] != "Rocky Mountain"  # keeps each name next to its own line, clear of the national one
        ax.text(YEAR1 - 0.1, ((1 - gg.lam.iloc[-5:]).min() * 0.93 if below else (1 - gg.lam.iloc[-1]) * 1.06), NAMES[k], fontsize=SMALL_PT, color="#222",
                va="top" if below else "bottom", ha="right", path_effects=[mpl.patheffects.withStroke(linewidth=2.0, foreground="white")])
nat = u[u.scheme == "Global CRC"].groupby("FIRE_YEAR").lam.first().rsub(1)
ax.plot(nat.index, nat.values, color=NAT_GREY, lw=1.4, ls="--", zorder=4)
ax.set_yscale("log"); ax.set_ylim(0.008, 0.08); ax.set_yticks([0.01, 0.02, 0.05]); ax.set_yticklabels(["0.01", "0.02", "0.05"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlim(YEAR0, YEAR1); ax.set_xticks([2015, 2018, 2021, 2024])
ax.set_ylabel("cut-off (log)"); ax.set_xlabel("fire year")
head(ax, "a", "Cut-off over time")
ax.legend(handles=[Line2D([], [], color="#D5D5D5", lw=0.8, label="GeoCRC, other areas"),
                   Line2D([], [], color=NAT_GREY, lw=1.4, ls="--", label="standard CRC cut-off")],
          loc="upper left", bbox_to_anchor=(0.02, LEG_Y), bbox_transform=fig.transFigure, ncol=1, handlelength=1.8,
          borderaxespad=0)
ax = axs[1]
ax.plot([0.08, 0.52], [0.08, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
ax.text(0.47, 0.52, "risk = α", color=ALPHA_RED, fontsize=SMALL_PT, ha="right", rotation=38)
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.pooled, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.55); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("tolerance α"); ax.set_ylabel("share not flagged, all areas")
head(ax, "b", "All areas")
ax = axs[2]
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.n_holm, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(-0.3, 6); ax.set_yticks(range(6)); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("tolerance α"); ax.set_ylabel("areas significantly above α\n(of 9)", linespacing=1.1)
ax.text(0.31, 5.2, "GeoCRC and regional plug-in", fontsize=SMALL_PT, color=GEO_BLUE, ha="center")
head(ax, "c", "Areas above α")
ax = axs[3]
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.cost, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.8); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("tolerance α"); ax.set_ylabel("share of small fires flagged")
head(ax, "d", "The cost")
fig.legend([Line2D([], [], **st) for _, st in SCH.values()], [lab for lab, _ in SCH.values()], loc="upper center", ncol=2,
           bbox_to_anchor=(0.655, LEG_Y), borderaxespad=0, columnspacing=1.6, handlelength=2.2)
fig.savefig(OUT / "figS_wildfire-tolerance.png", dpi=300); fig.savefig(OUT / "figS_wildfire-tolerance.pdf")
print(A.round(3).to_string())
