"""Figure 1 component (REAL): the forecast at evening t for Black River above Malaga, NM, for Xiayin to assemble by hand.
Line: observed daily flow over the 10 days up to t = 11 Sep 2013 (known at t). The LSTM (EXP-003) issues one number at t, the
highest daily flow of the next three days (0.185 mm/day); it is drawn as a dashed level over t..t+3 with an open circle (the
model's prediction; it is not a daily trajectory). Grey dashes: the flow observed afterwards (learned later). Red: the flood
level (observed 2-year flow). Caravan streamflow + EXP-003 predictions from the local data root.
Type follows the AAG graphics guidelines (text > 6 pt at final size, Arial, lines >= 0.3 pt).
Output: components/c2_forecast{,_nolabels}.{svg,pdf,tiff,png}. Run with PYTHONPATH=../../src."""
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REGIMECRC_DATA", "/Users/xiayinlou/Academy/Research/Project/2026/RegimeCRC/dataset")) / "caravan"
GAUGE, T = "hysets_08405500", pd.Timestamp("2013-09-11")
ex = pd.read_csv(HERE.parent / "EXP-003-flood-lstm" / "fig_extract_example.csv")
Q2, FC = float(ex.q2.iloc[0]), float(ex.fc.iloc[0])                  # flood level; LSTM forecast at t (mm/day)
INK, MUTED, LATER = "#1A1A1A", "#6B6B6B", "#9E9E9E"
FLOW, FLOOD = "#2B5F9E", "#B2282B"

mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})

q = pd.read_parquet(DATA / "pred.parquet", filters=[("gauge_id", "==", GAUGE)])
q = q[(q.date >= T - pd.Timedelta(days=10)) & (q.date <= T + pd.Timedelta(days=3))].sort_values("date")
q["d"] = (q.date - T).dt.days
assert abs(float(q.loc[q.d == 0, "q_pred"].iloc[0]) - FC) < 1e-6      # the forecast issued at t
known, later = q[q.d <= 0], q[q.d >= 0]

W, H = 75.0, 48.0                                                    # mm
out = HERE / "components"; out.mkdir(exist_ok=True)
for labels in (True, False):
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0.17, 0.16, 0.66, 0.66])
    ax.axvspan(0, 3, color="#EFEFEF", lw=0, zorder=0)                # the next three days
    ax.plot(known.d, known.q_obs.clip(lower=0.01), color=FLOW, lw=1.2, zorder=3)
    ax.plot(later.d, later.q_obs.clip(lower=0.01), color=LATER, lw=1.0, ls=(0, (2.5, 1.5)), zorder=2)
    ax.axhline(Q2, color=FLOOD, lw=0.8, zorder=1)
    ax.plot([0, 3], [FC, FC], color=INK, lw=1.0, ls=(0, (3, 1.5)), zorder=4)
    ax.scatter([1.5], [FC], s=26, facecolor="white", edgecolor=INK, linewidth=1.0, zorder=5)
    ax.axvline(0, color=INK, lw=0.6, zorder=2)
    ax.set_yscale("log"); ax.set_ylim(0.007, 4); ax.set_xlim(-10.3, 3.2)
    ax.set_yticks([0.01, 0.1, 1]); ax.minorticks_off()
    ax.set_xticks([-10, -5, 0, 3])
    if labels:
        ax.set_yticklabels(["0.01", "0.1", "1"]); ax.set_xticklabels(["t − 10 d", "t − 5 d", "t", "t + 3 d"])
        ax.tick_params(labelsize=7.5)
        ax.set_ylabel("flow (mm/day)", fontsize=8.0, labelpad=2)
        ax.text(-10.0, Q2 * 1.15, "flood level", fontsize=7.5, color=FLOOD, va="bottom")
        ax.annotate("LSTM forecast:\nhighest flow of\nthe next 3 days", (0, FC), xytext=(-4, 0), textcoords="offset points",
                    fontsize=7.5, ha="right", va="center", color=INK, linespacing=1.05)
        ax.text(3.5, 0.6, "observed\nafter t", fontsize=7.0, color=LATER, ha="left", va="center", linespacing=1.0)
        ax.text(-5, 0.0125, "observed up to t", fontsize=7.5, color=FLOW, ha="center", va="bottom")
        fig.text(0.02, 0.98, "Black River above Malaga", fontsize=8.5, fontweight="bold", va="top")
        fig.text(0.02, 0.905, "evening t = 11 Sep 2013", fontsize=7.5, color=MUTED, va="top")
    else:
        ax.set_yticklabels([]); ax.set_xticklabels([])
    name = "c2_forecast" if labels else "c2_forecast_nolabels"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)
print(f"{W:.0f} x {H:.0f} mm; forecast {FC:.3f}, flood level {Q2:.3f}, max afterwards {later.q_obs.max():.2f} mm/day")
