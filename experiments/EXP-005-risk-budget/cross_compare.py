"""Cross-case comparison figure: Global CRC vs RegimeCRC (and the regional plug-in) in every region of the three cases.

One row block per case (flood, wildfire, earthquake). Left: mean decision loss per region (intervals in compare_table.csv), pooled row
first, regions ordered by the Global CRC loss; the red line is the case's alpha. Right: the cost of the same rule in the
same region, in the case's own decision unit. Region names in bold: Global CRC above alpha (point estimate).
Replaces the per-case F3 figures and cross_risk_budget (archived 2026-10-13).

Inputs: experiments/EXP-00{3,4,1}/compare_table.csv (written by `python figures.py table` in each case folder).
Output: figures/cross_compare.{svg,pdf,png}.

    python cross_compare.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paperfigs import plotting as M

GNAME = {"EACC": "Eastern Area", "GBCC": "Great Basin", "NRCC": "Northern Rockies", "NWCC": "Northwest", "ONCC": "Northern California",
         "OSCC": "Southern California", "RMCC": "Rocky Mountain", "SACC": "Southern Area", "SWCC": "Southwest"}
CASES = [  # folder, title, alpha, loss label, cost label, cost scale, log cost axis, unit
    ("EXP-003-flood-lstm", "Flood alerts: 17 HydroBASINS regions, region-years 2007-2018", 0.3,
     "Share of floods not warned 1-3 days ahead", "Days on alert per basin-year", 1.0, True),
    ("EXP-004-fpa-fod", "Wildfire flags: 9 GACCs, GACC-years 2015-2024", 0.25,
     "Share of large fires not flagged", "Share of small fires flagged", 1.0, False),
    ("EXP-001-earthquake-ipe", "Earthquake intensity: 2 NSHM regions, events 2007-2024", 0.1,
     "Share of felt reports above issued intensity", "Area issued MMI ≥ VI per event (1,000 km²)", 1.0, True)]
GL, RG = "#8C8C8C", M.C["regime"]
MK = {"g": dict(marker="s", ms=3.6, color=GL, mec="white", mew=0.4),                  # Global CRC: grey square
      "r": dict(marker="o", ms=4.0, color=RG, mec="white", mew=0.4),                  # RegimeCRC: blue disc
      "p": dict(marker="^", ms=3.8, color=RG, mfc="white", mew=0.8)}                  # regional plug-in: hollow triangle


def load(folder):
    T = pd.read_csv(ROOT / "experiments" / folder / "compare_table.csv")
    T["name"] = T.name.map(lambda n: GNAME.get(n, n)).str.replace(r"Pooled \(.*\)", "Pooled", regex=True)
    pooled, rest = T.iloc[:1], T.iloc[1:].sort_values("g_loss", ascending=False)
    return pd.concat([pooled, rest], ignore_index=True)


def draw(fig, gs_row, T, title, alpha, loss_label, cost_label, logc, letters, first):
    y = np.arange(len(T), dtype=float); y[1:] += 0.6                      # gap after the pooled row
    axl, axc = fig.add_subplot(gs_row[0]), fig.add_subplot(gs_row[1])
    for ax, q in ((axl, "loss"), (axc, "cost")):                         # one line per region joins the three rules
        v = T[[f"g_{q}", f"r_{q}", f"p_{q}"]]
        ax.hlines(y, v.min(axis=1), v.max(axis=1), color="#C8C8C8", lw=1.0, zorder=1)
        for k in ("g", "p", "r"):
            ax.plot(T[f"{k}_{q}"], y, ls="none", zorder=3 + (k == "r"), **MK[k])
    axl.axvline(alpha, color=M.C["alpha"], lw=0.8, ls="--", zorder=1)
    axl.text(alpha, -0.9, f" α = {alpha:g}", color=M.C["alpha"], fontsize=5.6, ha="left", va="bottom")
    if "r_def" in T:
        T = T.assign(name=[f"{nm}\n({int(n)} deferred)" if n else nm for nm, n in zip(T.name, T.r_def.fillna(0))])
    for ax in (axl, axc):
        ax.set_ylim(y.max() + 0.7, -1.0)
        ax.axhline(0.8, color="#D0D0D0", lw=0.5)
        ax.tick_params(axis="y", length=0, labelsize=5.8); ax.tick_params(axis="x", labelsize=5.8)
        ax.grid(axis="x", color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    axl.set_yticks(y); axl.set_yticklabels(T.name, linespacing=1.0)
    for lab, gl in zip(axl.get_yticklabels(), T.g_loss):
        if gl > alpha:
            lab.set_fontweight("bold")
    axc.set_yticks(y); axc.set_yticklabels([])
    hi = max(T[["g_loss", "r_loss", "p_loss"]].max().max(), alpha) * 1.12
    axl.set_xlim(0, min(1.0, hi + 0.08))
    if logc:
        axc.set_xscale("log")
        tk = [t for t in (0.5, 1, 2, 3, 5, 10, 20, 30, 50, 100) if T[["g_cost", "r_cost", "p_cost"]].min().min() / 1.3 <= t
              <= T[["g_cost", "r_cost", "p_cost"]].max().max() * 1.3]
        axc.set_xticks(tk); axc.set_xticklabels([f"{t:g}" for t in tk])
        axc.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    axl.set_xlabel(loss_label, fontsize=6.2); axc.set_xlabel(cost_label, fontsize=6.2)
    M.head(axl, letters[0], title, lift=14 if first else 6, dx=-2)
    if first:
        for ax, t in ((axl, "Risk in each region"), (axc, "Cost of the same rule")):
            ax.annotate(t, xy=(0.5, 1), xycoords="axes fraction", xytext=(0, 11), textcoords="offset points", ha="center",
                        va="bottom", fontsize=6.4, color="#4D4D4D", fontstyle="italic")
    return axl, axc


def main():
    data = [load(c[0]) for c in CASES]
    rows = [len(T) + 0.6 for T in data]
    fig = plt.figure(figsize=(M.DOUBLE, 0.135 * sum(rows) + 3.0))
    gs = GridSpec(len(CASES), 2, figure=fig, height_ratios=[r + 4.5 for r in rows], width_ratios=[1.45, 1.0],
                  hspace=0.55, wspace=0.08, top=0.95, bottom=0.08, left=0.2, right=0.98)
    for i, ((folder, title, a, ll, cl, _, logc), T) in enumerate(zip(CASES, data)):
        draw(fig, (gs[i, 0], gs[i, 1]), T, title, a, ll, cl, logc, "abc"[i], i == 0)
    fig.legend(handles=[Line2D([], [], ls="none", label="Global CRC (one threshold for all regions)", **MK["g"]),
                        Line2D([], [], ls="none", label="RegimeCRC (one threshold per region)", **MK["r"]),
                        Line2D([], [], ls="none", label="Regional plug-in (no CRC correction)", **MK["p"])],
               loc="lower center", ncol=3, fontsize=6.0, frameon=False, bbox_to_anchor=(0.55, 0.0))
    M.save_pub(fig, ROOT / "figures", "cross_compare")


if __name__ == "__main__":
    main()
