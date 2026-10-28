"""Earthquake supplementary figure (REAL data): a each region's GeoCRC margin over the scored events at alpha 0.1, with
the national margin; b-c share of felt-report places above the issued intensity against the promised alpha, CEUS and
West; d area issued MMI >= VI per CEUS event against alpha. Rules: one national CRC, regional plug-in, regional bias
correction + one national CRC (the IPE shifted by the region's mean past residual, then calibrated nationally), GeoCRC."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from eq_common import *

style()
sw = pd.read_csv(EXP / "alpha_sweep.csv")
u = pd.read_csv(EXP / "units.csv"); u = u[np.isclose(u.alpha.fillna(-1), ALPHA)]
u["t"] = pd.to_datetime(u.time, utc=True, format="ISO8601")
BC = "#8C6D31"
SCH = {"Global CRC": (RULES[1], dict(RULE_MARK["national"], lw=1.1)),
       "Regional plug-in": ("Regional plug-in (no CRC correction)", dict(RULE_MARK["plugin"], lw=1.1)),
       "Regional bias correction + Global CRC": ("Regional bias correction + standard CRC",
                                                 dict(marker="D", ms=3.0, color=BC, mfc="white", mec=BC, mew=0.8, lw=1.1)),
       "RegimeCRC": ("GeoCRC (one margin per region)", dict(RULE_MARK["geo"], lw=1.4))}
fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.33, wspace=0.45)


def head(ax, L, t):
    """Panel header in the style of Figures 1 and 2 (bold Aptos letter, regular Aptos title)."""
    from matplotlib.transforms import offset_copy
    ax.text(-0.18, 1.06, L, transform=ax.transAxes, fontproperties=head_font(True), va="bottom")
    ax.text(-0.18, 1.06, t, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(), units="points"),
            fontproperties=head_font(False), va="bottom")


ax = axs[0]
g = u[u.scheme == "RegimeCRC (NSHM)"]
for reg, ls in (("West", "-"), ("CEUS", "-")):
    d = g[g.region == reg].sort_values("t")
    ax.plot(d.t, d.lam, color=REGC[reg], lw=1.2, marker="o", ms=1.8, ls=ls)
    ok = d[d.lam.notna()]
    ax.text(ok.t.iloc[-1], ok.lam.iloc[-1] + 0.18, reg, fontsize=5.4, color="#222", ha="right", va="bottom", fontweight="bold")
    nd = d[d.lam.isna()]
    ax.scatter(nd.t, np.full(len(nd), 0.15), marker="x", s=16, color=HOLD, lw=0.9, zorder=4)
n = u[u.scheme == "Global CRC"].sort_values("t")
ax.plot(n.t, n.lam, color=NAT_GREY, lw=1.2, ls="--", label="standard CRC margin")
ax.text(n.t.iloc[0], 0.32, "x: CEUS deferred", fontsize=5.2, color=HOLD)
ax.set_ylim(0, 4.0); ax.set_ylabel("margin λ (MMI)", fontsize=6); ax.set_xlabel("event date", fontsize=6)
ax.xaxis.set_major_locator(mpl.dates.YearLocator(5)); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
ax.tick_params(labelsize=5.6); head(ax, "a", "Margin over time")
ax.legend(fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, columnspacing=0.8, handlelength=1.6)
for ax, reg, L in ((axs[1], "CEUS", "b"), (axs[2], "West", "c")):
    ax.plot([0.03, 0.52], [0.03, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
    for sch, (lab, st) in SCH.items():
        d = sw[(sw.scheme == sch) & (sw.audit == reg)].sort_values("alpha")
        ax.plot(d.alpha, d.mean_loss, **st)
        sig = d[d.p_t_holm < 0.05]
        ax.scatter(sig.alpha, sig.mean_loss, s=40, facecolors="none", edgecolors=BAD, lw=0.8, zorder=5)
    ax.set_xlim(0.03, 0.52); ax.set_ylim(0, 0.8 if reg == "CEUS" else 0.55); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("share of places above issued", fontsize=6)
    ax.tick_params(labelsize=5.6); head(ax, L, f"{reg}: risk against α")
axs[1].text(0.50, 0.03, "red ring: significantly\nabove α (Holm)", fontsize=5.2, color=BAD, ha="right", va="bottom")
ax = axs[3]
for sch, (lab, st) in SCH.items():
    d = sw[(sw.scheme == sch) & (sw.audit == "CEUS")].sort_values("alpha")
    ax.plot(d.alpha, d.area6_mean_km2 / 1e3, **st)
ax.set_yscale("log"); ax.set_xlim(0.03, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_yticks([0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0.3", "1", "3", "10", "30"]); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel("promised α", fontsize=6); ax.set_ylabel("CEUS area issued ≥ VI\n(1,000 km² per event)", fontsize=6)
ax.tick_params(labelsize=5.6); head(ax, "d", "The cost in the CEUS")
fig.legend([Line2D([], [], **st) for _, st in SCH.values()], [lab for lab, _ in SCH.values()], loc="lower center", ncol=2,
           fontsize=5.8, bbox_to_anchor=(0.64, 0.0), columnspacing=1.4)
fig.savefig(OUT / "eq_supp.png", dpi=300); fig.savefig(OUT / "eq_supp.pdf")
