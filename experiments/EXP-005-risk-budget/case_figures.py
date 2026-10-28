"""EXP-005 per-case risk-budget figures (F4): what each risk level alpha costs, case by case.

For each case, from its alpha_sweep.csv (alpha 0.05-0.5; same units, curves and time-forward rules as its run.py):
  a  budget against alpha for Global CRC and RegimeCRC (unit-weighted over units that were not deferred); a red ring marks
     an alpha at which at least one region's 95% unit-bootstrap interval lies entirely above alpha; dotted, right axis:
     share of units deferred;
  b  RegimeCRC budget by region against alpha (where the budget goes);
  c  budget against the worst regional risk, both schemes, one point per alpha: the cost of keeping every region within a
     given risk (lower left is better).
Output: figures/{eq,fire,flood}_F4_risk_budget (the Brazil crop_F4 is archived with EXP-002, 2026-10-11).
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
from regimecrc import plotting as M

GACC = {"EACC": "Eastern Area", "GBCC": "Great Basin", "NRCC": "Northern Rockies", "NWCC": "Northwest", "ONCC": "N. California",
        "OSCC": "S. California", "RMCC": "Rocky Mountain", "SACC": "Southern Area", "SWCC": "Southwest"}
HYBAS = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie", "7030008720": "California",
         "7030014930": "Columbia", "7030073620": "Great Basin", "7030008710": "Colorado River", "7030049270": "Rio Grande",
         "7030022240": "Nelson-Saskatchewan", "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri",
         "7030046750": "Lower Mississippi", "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence",
         "7030038340": "US Northeast", "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
# prefix, experiment, title, risk (axis), budget (axis), regions, region names, log budget axis
CASES = [("eq", "EXP-001-earthquake-ipe", "Earthquake shaking (IPE)", "share of boxes underestimated", "Margin (MMI units)",
          "West / CEUS", {}, False),
         ("fire", "EXP-004-fpa-fod", "Large-fire flag (XGBoost)", "share of large fires not flagged", "Share of small fires flagged",
          "GACCs", GACC, False),
         ("flood", "EXP-003-flood-lstm", "Flood alerts (LSTM forecast)", "share of floods not warned", "Days on alert per basin-year",
          "HydroBASINS regions", HYBAS, True)]
COL = {"Global CRC": M.C["pooled"], "RegimeCRC": M.C["regime"]}
PLUG = "Regional plug-in"                                                  # R1 C1/FG7: drawn hollow and dashed where swept
# (the wildfire sweep names its GACC plug-in 'Regional plug-in' as well)
# fixed region colours where the case's other figures use them (R1 FG11; palettes validated for colour-vision deficiency);
# regions not listed are drawn grey
FIXED = {"eq": {"West": "#2F6DB0", "CEUS": "#C47B2B"},
         "fire": {"Rocky Mountain": "#2F6DB0", "Eastern Area": "#C47B2B", "Southern Area": "#19A67B"},
         "flood": {"Texas Gulf": "#C47B2B", "Columbia": "#19A67B", "US Southeast": "#6D19A6"}}
QUAL = ["#2F6DB0", "#C47B2B", "#5B8C5A", "#7B4F9E", "#B2182B", "#3B8E8E", "#8C6D31", "#D16BA5", "#4D4D4D"]


def summary(S):
    """Per scheme and alpha: unit-weighted budget over certified units, share deferred, worst regional loss, regions whose
    interval lies above alpha."""
    rows = []
    for (sch, a), d in S.groupby(["scheme", "alpha"]):
        cert = d.units - d.deferred; ok = cert > 0
        rows.append(dict(scheme=sch, alpha=a, cost=np.average(d.cost[ok], weights=cert[ok]) if ok.any() else np.nan,
                         deferred=d.deferred.sum() / d.units.sum(), worst=d.mean_loss[ok].max(),
                         over_sig=int((d.ci_lo[ok] > a + 1e-12).sum())))
    return pd.DataFrame(rows)


def spread(y, gap):
    o = np.argsort(y); z = np.asarray(y, float)[o]
    for k in range(1, len(z)):
        z[k] = max(z[k], z[k - 1] + gap)
    out = np.empty_like(z); out[o] = z
    return out


def figure(prefix, exp, title, risk, budget, regions, names, logy, fn="alpha_sweep.csv"):
    bl = budget[0].lower() + budget[1:]
    S = pd.read_csv(ROOT / "experiments" / exp / fn, dtype={"audit": str})
    T = summary(S)
    fig = plt.figure(figsize=(M.DOUBLE, 2.55))
    gs = GridSpec(1, 3, figure=fig, wspace=0.62, left=0.07, right=0.97, top=0.8, bottom=0.2)
    fig.text(0.5, 0.97, f"{title}: what each risk level costs (risk = {risk}; regions = {regions})", ha="center", va="top", fontsize=7)

    ax = fig.add_subplot(gs[0])
    for sch, c in COL.items():
        e = T[T.scheme == sch]
        ax.plot(e.alpha, e.cost, color=c, marker="o", ms=3, lw=1.1, label=sch, zorder=3)
        bad = e[e.over_sig > 0]
        ax.scatter(bad.alpha, bad.cost, s=55, facecolors="none", edgecolors=M.C["alpha"], linewidths=0.9, zorder=4)
    if (T.scheme == PLUG).any():
        e = T[T.scheme == PLUG]
        ax.plot(e.alpha, e.cost, color=M.C["regime"], marker="o", ms=3, mfc="white", lw=0.8, ls=(0, (2, 1)), zorder=3)
    if logy:
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlim(0, 0.53); ax.set_xlabel("α (tolerated risk)"); ax.set_ylabel(f"Budget: {bl}")
    if (T.deferred > 0).any():
        a2 = ax.twinx()
        for sch, c in COL.items():
            e = T[T.scheme == sch]
            a2.plot(e.alpha, e.deferred, color=c, lw=0.8, ls=":")
        a2.set_ylim(0, 1); a2.set_ylabel("share deferred (dotted)", fontsize=5.2, color="#767676")
        a2.tick_params(labelsize=4.8, colors="#767676"); a2.spines["right"].set_visible(True); a2.spines["right"].set_linewidth(0.5)
    ax.legend(handles=[Line2D([], [], color=c, marker="o", ms=3, lw=1.1, label=s) for s, c in COL.items()]
              + ([Line2D([], [], color=M.C["regime"], marker="o", ms=3, mfc="white", lw=0.8, ls=(0, (2, 1)), label=PLUG)]
                 if (T.scheme == PLUG).any() else [])
              + [Line2D([], [], marker="o", ls="none", ms=6, mfc="none", mec=M.C["alpha"], label="≥ 1 region significantly above α")],
              fontsize=5.6, loc="upper right", handlelength=1.4)
    M.mtitle(ax, "Budget against α"); M.label(ax, "a", x=-0.3)

    ax = fig.add_subplot(gs[1])
    R = S[S.scheme == "RegimeCRC"].copy()
    R["name"] = R.audit.map(lambda r: names.get(r, r))
    ref = R[np.isclose(R.alpha, 0.2)].set_index("name").cost.sort_values()
    many = len(ref) > 9
    fixed = FIXED.get(prefix)
    hi = set(fixed) & set(ref.index) if fixed else (set(ref.index[-3:]) | set(ref.index[:3]) if many else set(ref.index))
    labs = []
    for k, (nm, d) in enumerate(R.sort_values("alpha").groupby("name")):
        on = nm in hi
        col = (fixed[nm] if fixed else QUAL[sorted(hi).index(nm) % len(QUAL)]) if on else "#C9C9C9"
        ax.plot(d.alpha, d.cost, color=col, lw=1.0 if on else 0.6, marker="o" if on else None, ms=2, zorder=3 if on else 2)
        if on:
            labs.append((nm, float(d.cost.iloc[-1]), col))
    if logy:
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    lo, hi_ = ax.get_ylim()
    ys = [np.log10(v) if logy else v for _, v, _ in labs]
    span = (np.log10(hi_) - np.log10(lo)) if logy else (hi_ - lo)
    if np.ptp(ys) < 0.2 * span:                                         # end points bunch together: use a legend
        ax.legend(handles=[Line2D([], [], color=col, marker="o", ms=2, lw=1.0, label=nm) for nm, _, col in labs],
                  fontsize=5.6, loc="upper right", handlelength=1.4)
    else:
        for (nm, _, col), y in zip(labs, spread(ys, 0.07 * span)):
            ax.text(0.515, 10 ** y if logy else y, nm, fontsize=5.6, color=col, va="center", ha="left")
    ax.set_xlim(0, 0.5); ax.set_xlabel("α (tolerated risk)"); ax.set_ylabel(f"Budget by region: {bl}")
    sub = "\n(grey: other regions)" if fixed and len(hi) < len(ref) else ("\n(3 highest and 3 lowest at α = 0.2; grey: others)" if many and not fixed else "")
    M.mtitle(ax, "RegimeCRC budget by region" + sub); M.label(ax, "b", x=-0.3)

    ax = fig.add_subplot(gs[2])
    for sch, c in COL.items():
        e = T[T.scheme == sch].sort_values("alpha")
        ax.plot(e.worst, e.cost, color=c, marker="o", ms=3, lw=1.1, zorder=3)
        for _, r in e.iterrows():
            if np.isclose(r.alpha, [0.05, 0.1, 0.2, 0.3, 0.5]).any():
                ax.annotate(f"{r.alpha:g}", (r.worst, r.cost), xytext=(3, 2), textcoords="offset points", fontsize=5.4, color=c)
    if (T.scheme == PLUG).any():
        e = T[T.scheme == PLUG].sort_values("alpha")
        ax.plot(e.worst, e.cost, color=M.C["regime"], marker="o", ms=3, mfc="white", lw=0.8, ls=(0, (2, 1)), zorder=3)
    if logy:
        ax.set_yscale("log"); ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
    ax.set_xlim(0, max(0.55, float(T.worst.max()) * 1.08))
    ax.set_xlabel("Worst regional risk"); ax.set_ylabel(f"Budget: {bl}")
    M.mtitle(ax, "Price of keeping every region\nwithin a risk (labels: α)"); M.label(ax, "c", x=-0.3)
    for a in fig.axes:
        a.tick_params(labelsize=6.0)
    M.save_pub(fig, ROOT / "figures", f"{prefix}_F4_risk_budget")
    return T.assign(case=prefix)


def main():
    want = sys.argv[1:]                                     # prefixes to draw (default: all)
    out = pd.concat([figure(*c) for c in CASES if not want or c[0] in want], ignore_index=True)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
