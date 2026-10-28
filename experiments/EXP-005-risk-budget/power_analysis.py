"""Power of the regional audit (R2-S4): the smallest excess over alpha that the paper's test detects with 80% power.

Test (as regimecrc.above_alpha_test, used for every 'significantly above alpha' statement): per region, a one-sided
one-sample t test of the scored units' losses against alpha, Holm-adjusted across the K regions of a case. When a single
region exceeds alpha, Holm compares its p value with 0.05 / K, so the minimum detectable excess (MDE) is computed at that
level (main) and, for reference, at 0.05 (no adjustment).

Inputs per region at the main alphas (flood region-years 2007-2018, alpha 0.3; wildfire GACC-years 2015-2024, alpha
0.25; earthquake events 2007-2024, alpha 0.1): n = units with a loss under GeoCRC (deferred units have none); sd = the
larger of the standard deviations of the region's unit losses under GeoCRC and under standard CRC. GeoCRC's
conservative settings compress the spread of its losses, and a region that truly exceeds alpha would vary more, so the
larger sd keeps the detectable excess from being understated.
  analytic   MDE = delta solving P(T' > t_{1-a, n-1}) = 0.8, T' noncentral t(n-1, delta sqrt(n) / sd);
  simulated  check: n draws of the region's centred losses (from the rule that gives the larger sd) moved to mean
             alpha + MDE and clipped to [0, 1], tested with Holm across all K regions (the other regions resampled from
             their GeoCRC losses); share of 2,000 runs that flag the region.
Outputs: power_mde.csv (this folder; per case x region), manuscript/tables/tabS_power.tex, printed summary.

    python power_analysis.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parent / "src"))
from regimecrc.audit import holm

POWER, LEVEL, NSIM = 0.8, 0.05, 2000


def units():
    f = pd.read_csv(EXP / "EXP-003-flood-lstm" / "units.csv", dtype={"region": str})
    f = f[f.scheme.isin(["RegimeCRC (HydroBASINS)", "Global CRC"]) & (f.alpha == 0.3) & (f.wy >= 2007)]
    w = pd.read_csv(EXP / "EXP-004-fpa-fod" / "units.csv")
    w = w[w.scheme.isin(["RegimeCRC (GACC)", "Global CRC"]) & (w.alpha == 0.25) & (w.FIRE_YEAR >= 2015) & (w.audit == w.gacc)]
    q = pd.read_csv(EXP / "EXP-001-earthquake-ipe" / "units.csv")
    q = q[q.scheme.isin(["RegimeCRC (NSHM)", "Global CRC"])]
    f = f.assign(geo=f.scheme.str.startswith("RegimeCRC")); w = w.assign(geo=w.scheme.str.startswith("RegimeCRC"))
    q = q.assign(geo=q.scheme.str.startswith("RegimeCRC"))
    return [("flood", 0.3, f.rename(columns={"region": "reg"})), ("wildfire", 0.25, w.rename(columns={"gacc": "reg"})),
            ("earthquake", 0.1, q.rename(columns={"region": "reg"}))]


def mde(n, sd, a):
    crit = stats.t.ppf(1 - a, n - 1)
    return optimize.brentq(lambda d: stats.nct.sf(crit, n - 1, d * np.sqrt(n) / sd) - POWER, 1e-6, 5.0)


def p_one_sided(x, alpha):
    x = x - alpha; sd = x.std(ddof=1)
    return stats.t.sf(x.mean() / (sd / np.sqrt(len(x))), len(x) - 1) if sd > 0 else (0.0 if x.mean() > 0 else 1.0)


def main():
    rng = np.random.default_rng(0)
    rows = []
    for case, alpha, d in units():
        d = d[d.loss.notna()]
        L = {g: x.loss.to_numpy(float) for g, x in d[d.geo].groupby("reg")}
        N = {g: x.loss.to_numpy(float) for g, x in d[~d.geo].groupby("reg")}
        K = len(L)
        for g, x in L.items():
            n, sd_geo, sd_nat = len(x), x.std(ddof=1), N[g].std(ddof=1)
            base = x if sd_geo >= sd_nat else N[g]; sd = base.std(ddof=1)
            m_holm, m_raw = mde(n, sd, LEVEL / K), mde(n, sd, LEVEL)
            hits = 0
            for _ in range(NSIM):
                ps, idx = [], None
                for h, y in L.items():
                    if h == g:
                        s_ = rng.choice(base, n, replace=True); s_ = np.clip(s_ - base.mean() + alpha + m_holm, 0, 1); idx = len(ps)
                    else:
                        s_ = rng.choice(y, len(y), replace=True)
                    ps.append(p_one_sided(s_, alpha))
                hits += np.asarray(holm(np.array(ps)))[idx] < LEVEL
            rows.append(dict(case=case, alpha=alpha, region=g, K=K, n=n, sd_geocrc=sd_geo, sd_national=sd_nat, sd_used=sd,
                             mean_loss_geocrc=x.mean(), mde_holm=m_holm, mde_unadjusted=m_raw, sim_power_at_mde=hits / NSIM))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / "power_mde.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))
    s = T.groupby("case").agg(K=("K", "first"), n_median=("n", "median"), mde_holm_median=("mde_holm", "median"),
                              mde_holm_min=("mde_holm", "min"), mde_holm_max=("mde_holm", "max"),
                              mde_raw_median=("mde_unadjusted", "median"), sim_power_median=("sim_power_at_mde", "median"))
    print(s.round(3).to_string())



def latex_table():
    """Supplementary table from power_mde.csv -> manuscript/tables/tabS_power.tex."""
    from supp_tables import FLOOD, FIRE                                     # region names as in the other tables
    T = pd.read_csv(HERE / "power_mde.csv", dtype={"region": str})
    names = {**FLOOD, **FIRE}
    title = {"flood": "Flood alerts", "wildfire": "Wildfire flags", "earthquake": "Earthquake intensity"}
    T = T.assign(name=T.region.map(lambda g: names.get(g, g)))
    lines = []
    for case, d in T.groupby("case", sort=False):
        r0 = d.iloc[0]
        lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{title[case]}}}, $\\alpha={r0.alpha:g}$, {r0.K} regions}}\\\\")
        for _, r in d.sort_values("name").iterrows():
            lines.append(f"{r['name']} & {r.n} & {r.sd_used:.3f} & {r.mde_holm:.3f} & "
                         f"{r.mde_unadjusted:.3f} & {r.sim_power_at_mde:.2f}\\\\")
        lines.append("\\midrule")
    body = "\n".join(lines[:-1])
    tex = (r"""% generated by experiments/EXP-005-risk-budget/power_analysis.py (latex_table) from power_mde.csv
\begin{table}[tbp]
\centering
\caption{The regional test detects only clear excesses over $\alpha$. For each region, the smallest excess of the mean loss over $\alpha$ that the one-sided $t$ test detects with 80\% power, at the Holm-adjusted level $0.05/K$ that applies when a single region exceeds $\alpha$, and without adjustment. $n$: scored units with a loss under GeoCRC; sd: the larger of the standard deviations of the region's unit losses under GeoCRC and under standard CRC. Simulated power: share of 2,000 resampled audits (Holm across all regions) that flag the region when its mean loss is $\alpha$ plus the adjusted excess. Regions in alphabetical order.}\label{tab:power}
\footnotesize\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrr}
\toprule
 & & & \multicolumn{2}{c}{Detectable excess} & Simulated\\
\cmidrule(lr){4-5}
Region & $n$ & sd & Holm-adjusted & unadjusted & power\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    (EXP.parent / "manuscript" / "tables" / "tabS_power.tex").write_text(tex)
    print("wrote tabS_power.tex")


if __name__ == "__main__":
    main()
    latex_table()
