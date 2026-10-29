"""R6 X6 supplementary figure: the price of a short history.

a  flood (alpha 0.3): pooled and worst-region share of floods not warned when each region calibrates on only its last k
   region-years with floods, with the mean effective target alpha_n = alpha - (1 - alpha) / n;
b  flood: alert days per basin-year against k;
c  earthquake, CEUS under GeoCRC (alpha 0.1): loss of each event and the effective target against the number of earlier
   CEUS events (events below the floor of 9 are deferred);
d  earthquake, CEUS: the margin issued against the number of earlier CEUS events.
Inputs: EXP-003 x6_short_history.csv (x6_short_history.py), EXP-001 units.csv. No explanatory text in the figure; the
caption carries it. House figure standard (2026-10-28): Aptos only (mathtext too), 180 mm wide, headings 9 pt, body
7 pt, ticks, legend and value labels 6.5 pt. Output: figures/figS_short-history.{pdf,png}.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import offset_copy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paperfigs.figstyle import style, head_font, head_dx, GEO_BLUE, ALPHA_RED, LATER, HOLD, SMALL_PT

style()
X = pd.read_csv(ROOT / "experiments/EXP-003-flood-lstm/x6_short_history.csv")
E = pd.read_csv(ROOT / "experiments/EXP-001-earthquake-ipe/units.csv")
c = E[(E.scheme == "RegimeCRC (NSHM)") & (E.region == "CEUS") & np.isclose(E.alpha, 0.1)].sort_values("n_past")

fig, axs = plt.subplots(1, 4, figsize=(7.09, 2.2))
fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.22, wspace=0.45)


def head(ax, L, t):
    ax.text(-0.22, 1.08, L, transform=ax.transAxes, fontproperties=head_font(True), va="bottom")
    ax.text(-0.22, 1.08, t, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(), units="points"),
            fontproperties=head_font(False), va="bottom")


x = np.arange(len(X)); lab = [str(k) for k in X.k]
ax = axs[0]
ax.axhline(0.3, color=ALPHA_RED, lw=0.8, ls="--")
ax.plot(x, X.eff_target_mean, color=LATER, lw=1.0, ls=(0, (2, 1)), marker="o", ms=2.6, mfc="white", label="effective target")   # alpha_n in the caption: a mathtext subscript would print at 4.5 pt
ax.plot(x, X.worst, color=GEO_BLUE, lw=1.0, marker="o", ms=3.4, mfc="white", label="worst region")
ax.plot(x, X.pooled, color=GEO_BLUE, lw=1.4, marker="o", ms=3.6, label="pooled")
ax.set_xticks(x, lab); ax.set_xlabel("earlier years with floods used (k)"); ax.set_ylabel("share of floods not warned")
ax.set_ylim(0, 0.4); ax.legend(loc="lower right", handlelength=1.6)
head(ax, "a", "Flood risk")

ax = axs[1]
ax.plot(x, X.alert_days, color=GEO_BLUE, lw=1.4, marker="o", ms=3.6)
for xi, v in zip(x, X.alert_days):                      # above right where the line falls, centred where it is flat
    flat = xi >= len(x) - 2
    ax.annotate(f"{v:.0f}", (xi, v), xytext=(0, 3.5) if flat else (3, 2), textcoords="offset points",
                ha="center" if flat else "left", va="bottom", fontsize=SMALL_PT, color="#333")
ax.set_yscale("log"); ax.set_ylim(10, 150); ax.set_yticks([10, 20, 50, 100], ["10", "20", "50", "100"])
ax.minorticks_off()
ax.set_xticks(x, lab); ax.set_xlabel("earlier years with floods used (k)"); ax.set_ylabel("alert days per basin-year")
head(ax, "b", "Flood cost")

ax = axs[2]
n = c.n_past.to_numpy(); dfr = c.lam.isna().to_numpy()
ax.add_patch(Rectangle((n.min() - 0.5, 0), n[dfr].max() - n.min() + 1, 0.12, facecolor="none", edgecolor=HOLD,
                       hatch="////", lw=0, alpha=0.5))
ax.axhline(0.1, color=ALPHA_RED, lw=0.8, ls="--")
ax.plot(n, np.clip(c.eff_target, 0, None), color=LATER, lw=1.0, ls=(0, (2, 1)))
ax.plot(n[~dfr], c.loss[~dfr], color=GEO_BLUE, lw=0, marker="o", ms=3.4)
ax.set_xlim(n.min() - 0.5, n.max() + 0.5); ax.set_ylim(0, 0.12)
ax.set_xlabel("earlier CEUS events"); ax.set_ylabel("share of places underestimated")
head(ax, "c", "Earthquake risk, CEUS")

ax = axs[3]
ax.add_patch(Rectangle((n.min() - 0.5, 0), n[dfr].max() - n.min() + 1, 4.2, facecolor="none", edgecolor=HOLD,
                       hatch="////", lw=0, alpha=0.5))
ax.plot(n[~dfr], c.lam[~dfr], color=GEO_BLUE, lw=1.2, marker="o", ms=3.0)
ax.set_xlim(n.min() - 0.5, n.max() + 0.5); ax.set_ylim(0, 4.2)
ax.set_xlabel("earlier CEUS events"); ax.set_ylabel("margin λ (MMI)")
head(ax, "d", "Earthquake cost, CEUS")

for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"figS_short-history.{ext}", dpi=300)
print("wrote figures/figS_short-history.{pdf,png}")
