"""Figure: what the regional promise costs (R8 C2), one row of four panels.

a    flood, alpha 0.3: one dot per region; x, share of floods not warned under standard CRC; y, change in days on alert per
     basin-year from standard CRC to GeoCRC; dot area, study basins; red ring, standard CRC significantly above alpha
     (one-sided t test, Holm); red dashes, alpha;
b-d  flood, wildfire, earthquake: every swept tolerance (step 0.005) of standard CRC (grey) and GeoCRC (blue) as (mean loss
     of the worst region, cost); red dashes, the case's own tolerance; large marker, the cheapest swept setting whose worst
     region is at or below it (equal_protection.csv). Settings that defer half or more of the units (wildfire: any) are left out.
Inputs: EXP-003 alpha_sweep.csv (per region, alpha 0.3), regions_flood.csv (study basins), risk_budget_fine.csv and
equal_protection.csv (figures.frontier). House figure standard (2026-10-28): Aptos, 180 mm wide, headings 9 pt, body 7 pt,
ticks and labels 6.5 pt; statement titles, one legend for all panels below, no explanatory text. Output: figures/fig_cost.{pdf,png}; prints the numbers the text cites.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import offset_copy
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paperfigs.figstyle import style, head_font, head_dx, GEO_BLUE, NAT_GREY, ALPHA_RED, BAD, KNOWN, SMALL_PT, WIDTH_IN

style()
S = pd.read_csv(ROOT / "experiments/EXP-003-flood-lstm/alpha_sweep.csv", dtype={"audit": str})
S = S[np.isclose(S.alpha, 0.3)]
G = pd.read_csv(HERE / "regions_flood.csv", dtype=str)
key = next(c for c in G.columns if G[c].str.fullmatch(r"\d{10}").all())
name = G.set_index(key).region
n = G.set_index(key).study_gauges.astype(int)
std = S[S.scheme == "Global CRC"].set_index("audit")
geo = S[S.scheme == "RegimeCRC"].set_index("audit")
R = pd.DataFrame(dict(loss=std.mean_loss, dstd=std.cost, dgeo=geo.cost, fail=std.p_t_holm < 0.05))
R["dd"], R["n"], R["name"] = R.dgeo - R.dstd, n, name
assert len(R) == 17 and R.n.sum() == 1207 and R.fail.sum() == 3
hi = R[R.loss > 0.3]
print(f"a: Pearson {np.corrcoef(R.loss, R.dd)[0, 1]:.3f}, Spearman {spearmanr(R.loss, R.dd)[0]:.3f}; {int((R.dd > 0).sum())} regions gain; "
      f"{len(hi)} regions above 0.3 gain {hi.dd.min():.1f} to {hi.dd.max():.1f} days")
print(R.sort_values("loss")[["name", "n", "loss", "dstd", "dgeo", "dd", "fail"]].round(3).to_string())

T = pd.read_csv(HERE / "risk_budget_fine.csv")
E = pd.read_csv(HERE / "equal_protection.csv")
CASES = [("Flood alerts (LSTM)", "Flood", 0.3, "flood alert days per basin-year", "{:.0f}"),
         ("Wildfire (XGBoost)", "Wildfire", 0.25, "small fires flagged", "{:.0%}"),
         ("Earthquake (IPE)", "Earthquake", 0.1, "mean margin (MMI units)", "{:.2f}")]

fig = plt.figure(figsize=(WIDTH_IN, 2.5))
gs = fig.add_gridspec(1, 4, left=0.062, right=0.985, bottom=0.285, top=0.865, wspace=0.47, width_ratios=[1.25, 1, 1, 1])
Y1 = 0.91                                                              # baseline of the titles


def head(x, L, t, y):
    fig.text(x, y, L, fontproperties=head_font(True), va="bottom")
    fig.text(x, y, t, transform=offset_copy(fig.transFigure, fig=fig, x=head_dx(), units="points"),
             fontproperties=head_font(False), va="bottom")


ax = fig.add_subplot(gs[0])
ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
ax.axvline(0.3, color=ALPHA_RED, lw=0.8, ls="--", zorder=0)
size = 5 + 0.33 * R.n
ax.scatter(R.loss, R.dd, s=size, color=KNOWN, alpha=0.75, lw=0, zorder=2)        # not a rule colour: a dot compares both rules
f = R[R.fail]
ax.scatter(f.loss, f.dd, s=size[f.index] + 26, facecolor="none", edgecolor=BAD, lw=0.9, zorder=3)
for nm, (dx, dy, ha) in {"Rio Grande": (-7, 0, "right"), "Texas Gulf": (0, -10, "center"), "US Northeast": (-9, 4, "right"),
                         "Columbia": (-4, -11, "left"), "Great Basin": (34, -6, "left")}.items():
    r = R[R.name == nm].iloc[0]
    lead = dict(arrowprops=dict(arrowstyle="-", lw=0.5, color="#777", shrinkA=0, shrinkB=2)) if nm == "Great Basin" else {}
    ax.annotate(nm, (r.loss, r.dd), xytext=(dx, dy), textcoords="offset points", fontsize=SMALL_PT, ha=ha, va="center", color="#333", **lead)
ax.set_xlim(0, 0.76); ax.set_ylim(-30, 62); ax.set_yticks([-20, 0, 20, 40, 60])
ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("floods not warned, standard CRC"); ax.set_ylabel("change in days on alert", labelpad=1)
head(0.016, "a", "Alert days follow the misses", Y1)

for k, (case, title, tol, ylab, fmt) in enumerate(CASES):
    ax = fig.add_subplot(gs[k + 1])
    ax.axvline(tol, color=ALPHA_RED, lw=0.8, ls="--", zorder=0)
    for sch, lab, col, mk in (("Global CRC", "standard CRC", NAT_GREY, "s"), ("RegimeCRC", "GeoCRC", GEO_BLUE, "o")):
        d = T[(T.case == case) & (T.scheme == sch)].sort_values("alpha")
        d = d[d.deferred == 0] if title == "Wildfire" else d[d.deferred < 0.5]      # as figures.frontier
        y = d.small_flagged_share if title == "Wildfire" else d.cost
        ax.plot(d.worst, y, color=col, lw=0.7, alpha=0.6, zorder=2)
        ax.plot(d.worst, y, ls="none", marker=mk, ms=1.7, mfc=col, mec="none", zorder=3)
        e = E[(E.case == case) & (E.scheme == sch) & np.isclose(E.worst_level, tol)].iloc[0]
        ax.plot([e.worst], [e.cost], ls="none", marker=mk, ms=5.2, mfc="white", mec=col, mew=1.3, zorder=5, label=lab)
        up = sch == "Global CRC"
        ax.annotate(fmt.format(e.cost), (e.worst, e.cost), xytext=(-8, 4) if up else (5, -3), textcoords="offset points",
                    ha="right" if up else "left", va="bottom" if up else "top", color=col, fontsize=SMALL_PT, weight="bold", zorder=6)
        print(f"{title} tol {tol} {lab}: alpha {e.alpha:.3f}, worst {e.worst:.3f}, cost {e.cost:.4g}, deferred {e.deferred:.3f}, "
              f"non-informative {e.non_informative:.3f}, monotone {e.worst_monotone}")
    if title == "Flood":
        ax.set_yscale("log"); ax.set_ylim(3, 400); ax.set_yticks([3, 10, 30, 100, 300], ["3", "10", "30", "100", "300"]); ax.minorticks_off()
    elif title == "Wildfire":
        ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    else:
        ax.set_ylim(0, 3); ax.set_yticks([0, 1, 2, 3])
    ax.set_xlim(0.8, -0.06); ax.set_xticks([0.8, 0.6, 0.4, 0.2, 0])
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    ax.set_xlabel("loss of the worst region"); ax.set_ylabel(ylab, labelpad=2)
    x0 = ax.get_position().x0 - 0.048
    head(x0, "bcd"[k], ("GeoCRC alerts less often", "GeoCRC flags fewer fires", "GeoCRC adds less margin")[k], Y1)

from matplotlib.lines import Line2D
hs = [Line2D([], [], color=NAT_GREY, lw=0.9, marker="s", ms=5.0, mfc="white", mew=1.3),
      Line2D([], [], color=GEO_BLUE, lw=0.9, marker="o", ms=5.0, mfc="white", mew=1.3),
      Line2D([], [], color=ALPHA_RED, lw=0.8, ls="--"),
      Line2D([], [], ls="none", marker="o", ms=6.0, mfc="none", mec=BAD, mew=0.9)]
fig.legend(hs, ["standard CRC", "GeoCRC", "tolerance α", "standard CRC significantly above α (Holm)"], loc="lower center", ncol=4,
           bbox_to_anchor=(0.52, 0.0), columnspacing=2.2, handlelength=2.0, handletextpad=0.5, borderaxespad=0.2)

for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"fig_cost.{ext}", dpi=300)
print("wrote figures/fig_cost.{pdf,png}")
