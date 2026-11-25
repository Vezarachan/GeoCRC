"""EXP-005: risk-budget trade-off across the four cases (alpha sweeps of Global CRC and RegimeCRC).

For each case and alpha (0.05-0.5), from the cases' alpha_sweep.csv (their sweep.py: same units, curves and time-forward
rules as each run.py; only alpha changes):
  row 1  worst regional mean loss against alpha (on or below the diagonal = every region keeps the promise);
  row 2  number of regions whose mean loss exceeds alpha (solid) and whose 95% unit-bootstrap interval lies entirely
         above alpha (dashed: failures that are not explained by the few test units);
  row 3  budget: the case's cost of acting at that alpha (unit-weighted over certified units), and the share of units
         deferred (dotted, right axis) where any.
Cases (2026-10-11: the paper keeps these three): earthquake (share of DYFI boxes underestimated; regions West/CEUS; cost
= margin in MMI units), wildfire (share of large fires not flagged; GACCs;
cost = share of small fires flagged), flood alerts (share of floods not warned 1-3 days ahead; HydroBASINS level 3;
cost = days on alert per basin-year).
Output: figures/cross_risk_budget, risk_budget_table.csv (this folder).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from paperfigs import plotting as M

CASES = [("EXP-001-earthquake-ipe", "Earthquake (IPE)", "share of boxes\nunderestimated", "Margin (MMI units)", "regions: West, CEUS"),
         ("EXP-004-fpa-fod", "Wildfire (XGBoost)", "share of large fires\nnot flagged", "Small fires flagged", "regions: 9 GACCs"),
         ("EXP-003-flood-lstm", "Flood alerts (LSTM)", "share of floods\nnot warned", "Days on alert\nper basin-year", "regions: 17 HydroBASINS")]
COL = {"Global CRC": M.C["pooled"], "RegimeCRC": M.C["regime"]}
TABLE_EXTRA = []        # 2026-10-11: the paper keeps EXP-001/003/004 (authors' decision); trial cases archived


def table(src="alpha_sweep.csv", out="risk_budget_table.csv"):
    """Risk-budget table (R1, T6): per case, scheme and alpha: pooled risk (unit-weighted over acting units), worst-region
    risk, regions above alpha by point estimate, by 95% interval and by a one-sided t test with Holm (where the case's
    sweep provides it), certified / non-informative / deferred shares, and cost (the case's budget column plus decision
    units where available). r1 = True when the case's sweep has the R1 columns (all current cases)."""
    rows = []
    for exp, name, fn in [(c[0], c[1], src) for c in CASES] + TABLE_EXTRA:
        S = pd.read_csv(ROOT / "experiments" / exp / fn)
        r1 = "p_t_holm" in S
        for (sch, a), d in S.groupby(["scheme", "alpha"], sort=False):
            cert = d.units - d.deferred
            ok = cert > 0
            row = dict(case=name, scheme=sch, alpha=a, r1=r1, regions=len(d),
                       pooled=np.average(d.mean_loss[ok], weights=cert[ok]) if ok.any() else np.nan,
                       worst=d.mean_loss[ok].max(), over=int((d.mean_loss[ok] > a + 1e-12).sum()),
                       over_sig=int((d.ci_lo[ok] > a + 1e-12).sum()),
                       over_holm=int((d.p_t_holm < 0.05).sum()) if r1 else np.nan,
                       cost=np.average(d.cost[ok], weights=cert[ok]) if ok.any() else np.nan,
                       deferred=d.deferred.sum() / d.units.sum())
            if "share_non_informative" in d:
                row["non_informative"] = np.average(d.share_non_informative, weights=d.units)
                row["certified"] = np.average(d.share_certified, weights=d.units)
            if "small_flagged" in d:                                     # wildfire decision units
                row["small_flagged_share"] = d.small_flagged.sum() / d.small_fires.sum()
                row["flagged_per_year"] = d.flagged.sum() / d.years.max()
                row["precision"] = d.caught.sum() / d.flagged.sum()
                row["lift"] = row["precision"] / (d.n_large.sum() / (d.small_fires.sum() + d.n_large.sum()))
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(HERE / out, index=False)
    return T


TOL = {"Flood alerts (LSTM)": 0.3, "Wildfire (XGBoost)": 0.25, "Earthquake (IPE)": 0.1}        # each case's own tolerance
LEVELS = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)


def frontier(levels=LEVELS):
    """Cost at equal protection of the worst region (R1 headline; R8 B). Each rule's tolerance is swept on a grid of step
    0.005 (alpha_sweep_fine.csv of each case); at each level, the rule's cost is that of its CHEAPEST swept setting whose
    worst region's mean loss is at or below the level. Nothing is interpolated (the pre-R8 version interpolated linearly
    over the coarse grid; kept as frontier_R1_preR8.csv). Settings that defer half or more of the units (wildfire: any) are
    left out.
    Wildfire cost = small fires flagged / small fires, pooled over all areas and years (as the figures); flood = alert days
    per basin-year, mean over region-years; earthquake = margin, mean over certified events. A rule with no swept setting
    at a level has no row. The worst region's loss is the realised one, so the comparison is made in hindsight.
    Outputs: risk_budget_fine.csv (every swept setting), equal_protection.csv (the chosen setting at each level),
    frontier_R1.csv (its cost, rules in columns)."""
    T = table("alpha_sweep_fine.csv", "risk_budget_fine.csv")
    rows = []
    for (case, sch), d in T.groupby(["case", "scheme"], sort=False):
        wf = case.startswith("Wildfire")                                # its pooled share counts every fire: no deferral allowed
        d = d[(d.deferred == 0 if wf else d.deferred < 0.5) & d.worst.notna()].sort_values("alpha").reset_index(drop=True)
        cost = d.small_flagged_share if wf else d.cost
        mono = bool((d.worst.diff().dropna() >= -1e-12).all())
        for lv in levels:
            ok = d.index[d.worst <= lv + 1e-12]
            if len(ok) == 0:
                continue
            k = cost[ok].idxmin()
            rows.append(dict(case=case, scheme=sch, worst_level=lv, alpha=d.alpha[k], worst=d.worst[k], cost=cost[k],
                             deferred=d.deferred[k], non_informative=d.non_informative[k] if "non_informative" in d else np.nan,
                             worst_monotone=mono, at_grid_end=bool(k == d.index[-1])))
    E = pd.DataFrame(rows)
    E.to_csv(HERE / "equal_protection.csv", index=False)
    F = E.pivot_table(index=["case", "worst_level"], columns="scheme", values="cost")
    F.to_csv(HERE / "frontier_R1.csv")
    return E


def main():
    T = table(); frontier()                                          # table and frontier stay in step with the figure
    fig = plt.figure(figsize=(M.DOUBLE, 5.6))
    gs = GridSpec(3, len(CASES), figure=fig, hspace=0.55, wspace=0.6)
    for j, (exp, name, loss, cost, regs) in enumerate(CASES):
        d = T[T.case == name]
        n = int(d.regions.max())
        ax = fig.add_subplot(gs[0, j])
        ax.plot([0, 0.55], [0, 0.55], color=M.C["alpha"], lw=0.7, ls="--")
        for sch, c in COL.items():
            e = d[d.scheme == sch]
            ax.plot(e.alpha, e.worst, color=c, marker="o", ms=2.5, lw=1.0, label=sch)
        e = d[d.scheme == "Regional plug-in"]                           # R1 C1/FG7
        ax.plot(e.alpha, e.worst, color=M.C["regime"], marker="o", ms=2.5, mfc="white", lw=0.8, ls=(0, (2, 1)), label="Regional plug-in")
        ax.set_xlim(0, 0.55); ax.set_ylim(0, max(0.55, float(d.worst.max()) * 1.05))
        ax.set_title(f"{name}\n{regs}", fontsize=6.0, pad=3)
        ax.set_ylabel(f"Worst region:\n{loss}", fontsize=5.4)
        if j == 0:
            ax.legend(fontsize=4.8, loc="upper left", handlelength=1.2)
            M.label(ax, "a", x=-0.42)
        ax = fig.add_subplot(gs[1, j])
        for sch, c in COL.items():
            e = d[d.scheme == sch]
            ax.plot(e.alpha, e.over, color=c, marker="o", ms=2.5, lw=1.0)
            ax.plot(e.alpha, e.over_sig, color=c, marker="o", ms=2.5, mfc="white", lw=0.8, ls="--")
        if j == 0:
            ax.plot([], [], color="#272727", marker="o", ms=2.5, lw=1.0, label="mean above α")
            ax.plot([], [], color="#272727", marker="o", ms=2.5, mfc="white", lw=0.8, ls="--", label="95% interval above α")
            ax.legend(fontsize=4.6, loc="upper left", handlelength=1.6)
        ax.set_xlim(0, 0.55); ax.set_ylim(-0.3, n + 0.3); ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
        ax.set_ylabel(f"Regions above α\n(of {n})", fontsize=5.4)
        if j == 0:
            M.label(ax, "b", x=-0.42)
        ax = fig.add_subplot(gs[2, j])
        for sch, c in COL.items():
            e = d[d.scheme == sch]
            ax.plot(e.alpha, e.cost, color=c, marker="o", ms=2.5, lw=1.0)
        ax.set_xlim(0, 0.55); ax.set_xlabel("α", fontsize=6); ax.set_ylabel(f"Budget:\n{cost.lower()}", fontsize=5.4)
        if exp.startswith("EXP-003"):                                       # alert days span two orders of magnitude
            ax.set_yscale("log"); ax.yaxis.set_major_formatter(plt.matplotlib.ticker.FormatStrFormatter("%g"))
        if (d.deferred > 0).any():
            ax2 = ax.twinx()
            for sch, c in COL.items():
                e = d[d.scheme == sch]
                ax2.plot(e.alpha, e.deferred, color=c, lw=0.8, ls=":")
            ax2.set_ylim(0, 1); ax2.tick_params(labelsize=4.6, length=1.5, colors="#767676")
            if j == len(CASES) - 1:
                ax2.set_ylabel("share deferred (dotted)", fontsize=5.0, color="#767676")
            ax2.spines["right"].set_visible(True); ax2.spines["right"].set_linewidth(0.5)
        if j == 0:
            M.label(ax, "c", x=-0.42)
    for ax in fig.axes:
        ax.tick_params(labelsize=5.2)
    fig.text(0.5, 0.005, "Each case calibrated on its own past units (strictly earlier events, seasons or years) and scored "
             "time-forward; α is the risk the decision maker accepts, the budget is what acting at that α costs.",
             ha="center", fontsize=5.4, color="#4D4D4D")
    M.save_pub(fig, ROOT / "figures", "cross_risk_budget")
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
