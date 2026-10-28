"""Wildfire supplementary figure (REAL data, R2 model): a each GACC's cut-off over the scored years at alpha 0.25 with the
national cut-off; b pooled share of large fires not flagged against alpha; c GACCs significantly above alpha (Holm);
d share of small fires flagged against alpha. Rules: one national CRC, regional plug-in, GeoCRC."""
import matplotlib as mpl, matplotlib.pyplot as plt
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
       "RegimeCRC": ("GeoCRC (one cut-off per GACC)", dict(RULE_MARK["geo"], lw=1.4))}
A = A[A.scheme.isin(SCH) & (A.alpha >= 0.1)]
fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.35), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.30, wspace=0.45)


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
        ax.text(YEAR1 - 0.1, ((1 - gg.lam.iloc[-5:]).min() * 0.93 if below else (1 - gg.lam.iloc[-1]) * 1.06), NAMES[k], fontsize=5.2, color="#222",
                va="top" if below else "bottom", ha="right")
nat = u[u.scheme == "Global CRC"].groupby("FIRE_YEAR").lam.first().rsub(1)
ax.plot(nat.index, nat.values, color=NAT_GREY, lw=1.4, ls="--", zorder=4)
ax.set_yscale("log"); ax.set_ylim(0.008, 0.08); ax.set_yticks([0.01, 0.02, 0.05]); ax.set_yticklabels(["0.01", "0.02", "0.05"])
ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlim(YEAR0, YEAR1); ax.set_xticks([2015, 2018, 2021, 2024]); ax.tick_params(labelsize=5.6)
ax.set_ylabel("cut-off (log)", fontsize=6); ax.set_xlabel("fire year", fontsize=6)
head(ax, "a", "Cut-off over time")
ax.legend(handles=[Line2D([], [], color="#D5D5D5", lw=0.8, label="GeoCRC, other areas"),
                   Line2D([], [], color=NAT_GREY, lw=1.4, ls="--", label="standard CRC cut-off")],
          fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=0.8, handlelength=1.6)
ax = axs[1]
ax.plot([0.08, 0.52], [0.08, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
ax.text(0.47, 0.52, "risk = α", color=ALPHA_RED, fontsize=5.4, ha="right", rotation=38)
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.pooled, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.55); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("share not flagged, all areas", fontsize=6)
ax.tick_params(labelsize=5.6); head(ax, "b", "All areas")
ax = axs[2]
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.n_holm, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(-0.3, 6); ax.set_yticks(range(6)); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("areas significantly above α (of 9)", fontsize=6)
ax.text(0.30, 5.15, "GeoCRC and regional plug-in:\n0 at every α", fontsize=5.4, color=GEO_BLUE, ha="center")
ax.tick_params(labelsize=5.6); head(ax, "c", "Areas above α")
ax = axs[3]
for sch, (lab, st) in SCH.items():
    d = A[A.scheme == sch]; ax.plot(d.alpha, d.cost, **st)
ax.set_xlim(0.08, 0.52); ax.set_ylim(0, 0.8); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("share of small fires flagged", fontsize=6)
ax.tick_params(labelsize=5.6); head(ax, "d", "The cost")
fig.legend([Line2D([], [], **st) for _, st in SCH.values()], [lab for lab, _ in SCH.values()], loc="lower center", ncol=3,
           fontsize=5.8, bbox_to_anchor=(0.64, 0.0), columnspacing=1.4)
fig.savefig(OUT / "fire_supp.png", dpi=300); fig.savefig(OUT / "fire_supp.pdf")
print(A.round(3).to_string())
