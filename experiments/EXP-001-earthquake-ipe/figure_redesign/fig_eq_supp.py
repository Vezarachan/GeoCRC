"""Earthquake supplementary figure (REAL data): a each region's GeoCRC margin over the scored events at alpha 0.1, with
the national margin; b-c share of felt-report places above the issued intensity against the tolerance alpha, CEUS and
West (red ring: significantly above alpha, one-sided t test with Holm adjustment, from alpha_sweep.csv); d area issued
MMI >= VI per CEUS event against alpha. Rules: one national CRC, regional plug-in, regional bias correction + one
national CRC (the IPE shifted by the region's mean past residual, then calibrated nationally), GeoCRC.
House standard 2026-10-28: Aptos, 9 pt headings, 7 pt labels, 6.5 pt floor at 180 mm."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from any cwd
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
fig, axs = plt.subplots(1, 4, figsize=(WIDTH_IN, 2.8), gridspec_kw=dict(width_ratios=[1.25, 1, 1, 1]))
fig.subplots_adjust(left=0.075, right=0.99, top=0.86, bottom=0.28, wspace=0.52)
H = Heads(fig)

ax = axs[0]
g = u[u.scheme == "RegimeCRC (NSHM)"]
for reg in ("West", "CEUS"):
    d = g[g.region == reg].sort_values("t")
    ax.plot(d.t, d.lam, color=REGC[reg], lw=1.2, marker="o", ms=1.8)
    ok = d[d.lam.notna()]
    up = reg == "CEUS"                                                    # West labelled below its line, clear of the dashes
    ax.text(ok.t.iloc[-1], ok.lam.iloc[-1] + (0.2 if up else -0.2), reg, fontsize=SMALL_PT, color="#222", ha="right",
            va="bottom" if up else "top", fontweight="bold")
    nd = d[d.lam.isna()]
    ax.scatter(nd.t, np.full(len(nd), 0.25), marker="x", s=16, color=HOLD, lw=0.9, zorder=4)
    if len(nd):
        ax.text(nd.t.max() + pd.Timedelta(days=330), 0.25, "CEUS deferred", fontsize=SMALL_PT, color=HOLD, va="center")
n = u[u.scheme == "Global CRC"].sort_values("t")
ax.plot(n.t, n.lam, color=NAT_GREY, lw=1.2, ls="--")
ax.text(n.t.iloc[-1], n.lam.iloc[-1] + 0.2, "standard CRC", fontsize=SMALL_PT, color=NAT_GREY, ha="right", va="bottom")
ax.set_ylim(0, 4.0); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_ylabel("margin λ (MMI)"); ax.set_xlabel("event date")
ax.xaxis.set_major_locator(mpl.dates.YearLocator(5)); ax.xaxis.set_major_formatter(mpl.dates.DateFormatter("%Y"))
H.add(ax, "a", "Margin over time", y=1.07)
for ax, reg, L in ((axs[1], "CEUS", "b"), (axs[2], "West", "c")):
    ax.plot([0.03, 0.52], [0.03, 0.52], color=ALPHA_RED, lw=0.8, ls="--")
    for sch, (lab, st) in SCH.items():
        d = sw[(sw.scheme == sch) & (sw.audit == reg)].sort_values("alpha")
        ax.plot(d.alpha, d.mean_loss, **st)
        sig = d[d.p_t_holm < 0.05]
        if len(sig):                                                     # an empty line would stretch the tight bbox
            ax.plot(sig.alpha, sig.mean_loss, ms=6.3, zorder=5, clip_on=False, **RING)
    ax.set_xlim(0.03, 0.52); ax.set_ylim(0, 0.86 if reg == "CEUS" else 0.55); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("tolerance α"); ax.set_ylabel("share of places above issued")
    H.add(ax, L, f"{reg}: risk against α", y=1.07)
ax = axs[3]
for sch, (lab, st) in SCH.items():
    d = sw[(sw.scheme == sch) & (sw.audit == "CEUS")].sort_values("alpha")
    ax.plot(d.alpha, d.area6_mean_km2 / 1e3, **st)
ax.set_yscale("log"); ax.set_xlim(0.03, 0.52); ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
ax.set_yticks([0.3, 1, 3, 10, 30]); ax.set_yticklabels(["0.3", "1", "3", "10", "30"]); ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
ax.set_xlabel("tolerance α"); ax.set_ylabel("CEUS area issued ≥ VI\n(1,000 km² per event)")
H.add(ax, "d", "The cost in the CEUS", y=1.07)
fig.legend([Line2D([], [], **st) for _, st in SCH.values()] + [Line2D([], [], ms=6.3, **RING)],
           [lab for lab, _ in SCH.values()] + [RING_LABEL], loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0),
           columnspacing=1.6, handlelength=2.2)
H.align({L: [a] for L, a in zip("abcd", axs)})
fig.savefig(OUT / "figS_earthquake-tolerance.png", dpi=600); fig.savefig(OUT / "figS_earthquake-tolerance.pdf")
