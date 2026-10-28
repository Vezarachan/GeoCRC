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
    T = pd.read_csv(HERE / "power_mde.csv", dtype={"region": str})
    names = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie", "7030008720": "California",
             "7030014930": "Columbia", "7030073620": "Great Basin", "7030008710": "Colorado River", "7030049270": "Rio Grande",
             "7030022240": "Nelson-Saskatchewan", "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri",
             "7030046750": "Lower Mississippi", "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence",
             "7030038340": "US Northeast", "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
    lines = []
    for case, d in T.groupby("case", sort=False):
        for k, (_, r) in enumerate(d.iterrows()):
            lab = f"{case} ($\\alpha={r.alpha:g}$, $K={r.K}$)" if k == 0 else ""
            lines.append(f"{lab} & {names.get(r.region, r.region)} & {r.n} & {r.sd_used:.3f} & {r.mde_holm:.3f} & "
                         f"{r.mde_unadjusted:.3f} & {r.sim_power_at_mde:.2f}\\\\")
        lines.append("\\midrule")
    body = "\n".join(lines[:-1])
    tex = (r"""\begin{longtable}{llrrrrr}
\caption{Power of the regional test. For each region, the smallest excess of the mean loss over $\alpha$ that the one-sided $t$ test detects with 80\% power, at the Holm-adjusted level $0.05/K$ that applies when a single region exceeds $\alpha$, and without adjustment. $n$: scored units with a loss under GeoCRC; sd: the larger of the standard deviations of the region's unit losses under GeoCRC and under standard CRC. Simulated: share of 2,000 resampled audits (Holm across all regions) that flag the region when its mean loss is $\alpha$ plus the adjusted excess. Source: \texttt{experiments/EXP-005-risk-budget/power\_analysis.py}, \texttt{power\_mde.csv}.}\label{tab:Spower}\\
\toprule
Case & Region & $n$ & sd & Excess (Holm) & Excess (unadj.) & Simulated power\\
\midrule\endhead
""" + body + r"""
\bottomrule
\end{longtable}
""")
    (EXP.parent / "manuscript" / "tables" / "tabS_power.tex").write_text(tex)
    print("wrote tabS_power.tex")


if __name__ == "__main__":
    main()
    latex_table()
