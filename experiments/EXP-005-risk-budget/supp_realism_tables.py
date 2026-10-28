"""Supplementary 'Realism check' tables (R3), one per case, as LaTeX fragments read straight from the case outputs.

Inputs: ../EXP-004-fpa-fod/realism_table.csv (W-R1, W-R2), ../EXP-003-flood-lstm/realism_table.csv (F-R1),
        ../EXP-001-earthquake-ipe/realism_table.csv (E-R1, E-R2). Nothing is recomputed.
Outputs: manuscript/tables/tabS_realism_{fire,flood,eq}.tex (Tables S4-S6 in order of appearance).

    python supp_realism_tables.py
"""
from __future__ import annotations
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP.parent / "manuscript" / "tables"


def p_fmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def fire():
    T = pd.read_csv(EXP / "EXP-004-fpa-fod" / "realism_table.csv")
    X = pd.read_csv(EXP / "EXP-004-fpa-fod" / "x10_recalibration_table.csv")              # R6 X10: per-GACC recalibration
    T = pd.concat([T, X[X.rule.str.startswith("recalibrated")]], ignore_index=True)
    name = {"ERC >= GACC 80th percentile (NFDRS-style)": ("ERC $\\geq$ area 80th percentile", "fixed rule"),
            "ERC >= GACC 90th percentile (NFDRS-style)": ("ERC $\\geq$ area 90th percentile", "fixed rule"),
            "ERC >= GACC 95th percentile (NFDRS-style)": ("ERC $\\geq$ area 95th percentile", "fixed rule"),
            "ERC >= GACC 97th percentile (NFDRS-style)": ("ERC $\\geq$ area 97th percentile", "fixed rule"),
            "ERC + one national CRC": ("ERC as score", "standard CRC"), "ERC + GeoCRC": ("ERC as score", "GeoCRC"),
            "XGBoost, uncalibrated default (0.5)": ("XGBoost (main model)", "default cut-off 0.5"),
            "XGBoost + one national CRC": ("XGBoost (main model)", "standard CRC"), "XGBoost + GeoCRC": ("XGBoost (main model)", "GeoCRC"),
            "recalibrated per GACC, default 0.5": ("XGBoost recalibrated per GACC", "default cut-off 0.5"),
            "recalibrated per GACC + standard CRC": ("XGBoost recalibrated per GACC", "standard CRC"),
            "recalibrated per GACC + GeoCRC": ("XGBoost recalibrated per GACC", "GeoCRC")}
    rows = []
    for _, r in T.iterrows():
        pr, ru = name[r.rule]
        rows.append(f"{pr} & {ru} & {r.pooled_risk:.3f} & {r.above_point} / {r.above_holm} & {r.worst_region} {r.worst_risk:.3f} & "
                    f"{r.sd_between:.3f} ({p_fmt(r.p_perm)}) & {r.small_flagged_share:.3f} & {r.small_flagged_per_year:,.0f} & "
                    f"{r.share_non_informative:.3f}\\\\")
    body = "\n".join(rows)
    return (r"""\begin{table}[ht]
\centering\scriptsize
\caption{Realism check, wildfire ($\alpha=0.25$, GACC-years 2015--2024). Rows 1--4: a fire-danger rule in the style of NFDRS staffing levels, flagging a fire when its day-before Energy Release Component (ERC) reaches a percentile of its area's ERC at the fires of 1992--2001. Rows 5--6: ERC as the score, mapped to $[0,1]$ by its pooled 1992--2001 distribution. Rows 7--9: the main XGBoost model. Rows 10--12: the same model recalibrated in each GACC by an isotonic regression fitted on the area's fires of 2002 to the previous year. Above $\alpha$: areas above $\alpha$ by point estimate / by the one-sided Holm-adjusted test. Spread: standard deviation of the areas' mean losses (permutation $p$). Source: \texttt{EXP-004/realism\_table.csv}, \texttt{x10\_recalibration\_table.csv}.}\label{tab:S4}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrlrrrr}
\toprule
Predictor & Rule & Pooled risk & Above $\alpha$ & Worst area & Spread ($p$) & Small fires flagged & per year & Non-inform.\\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def flood():
    T = pd.read_csv(EXP / "EXP-003-flood-lstm" / "realism_table.csv")
    rows = []
    for _, r in T.iterrows():
        lev, rule = r.rule.split(", uncalibrated") if ", uncalibrated" in r.rule else r.rule.split(" + ")
        rule = "no calibration ($\\lambda=1$)" if ", uncalibrated" in r.rule else rule.replace("one national CRC", "standard CRC")
        lev = lev.replace(" (GloFAS-style)", "").replace(" (stage-style)", " (fixed per gauge)")
        rows.append(f"{lev} & {rule} & {r.pooled_risk:.3f} & {r.above_point} / {r.above_holm} & {r.worst_risk:.3f} & "
                    f"{r.sd_between:.3f} ({p_fmt(r.p_perm)}) & {r.alert_days:.1f} & {r.share_non_informative:.3f}\\\\")
    return (r"""\begin{table}[ht]
\centering\scriptsize
\caption{Realism check, flood ($\alpha=0.3$, region-years 2007--2018). The same LSTM forecast and three alert scales: the model's own 2-year flow (the main rule; as operational systems define warning levels), the model's own 5-year flow (log-Pearson III of its 1982--1997 annual maxima) and the observed 2-year flow, a fixed level per gauge. Columns as in Table~\ref{tab:S4}; worst: the highest regional mean loss; cost: days on alert per basin-year. Source: \texttt{EXP-003/realism\_table.csv}.}\label{tab:S5}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrr}
\toprule
Alert scale & Rule & Pooled risk & Above $\alpha$ & Worst & Spread ($p$) & Alert days & Non-inform.\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def quake():
    T = pd.read_csv(EXP / "EXP-001-earthquake-ipe" / "realism_table.csv")
    pname = {"California IPE (transferred as is)": "California IPE", "Regional bias correction (E-R2)": "Regional bias correction",
             "Regionally refitted IPE (E-R1)": "Regionally refitted IPE"}
    rows = []
    for (pk, rule), d in T.groupby(["predictor", "rule"], sort=False):
        w, c = d.set_index("region").loc["West"], d.set_index("region").loc["CEUS"]
        rows.append(f"{pname[pk]} & {rule.replace('one national CRC', 'standard CRC')} & {w.risk:.3f} & {c.risk:.3f} & {int(c.deferred)} & {w.sd_between:.3f} ({p_fmt(w.p_perm)}) & "
                    f"{w.miss_vi_event_mean:.2f} & {c.miss_vi_event_mean:.2f} & {c.pop_vi_median:,.0f}\\\\")
    return (r"""\begin{table}[ht]
\centering\scriptsize
\caption{Realism check, earthquake ($\alpha=0.1$, events 2007--2024; West 79, CEUS 23). The regionally refitted IPE keeps the magnitude terms of the California equation and refits its intercept and distance terms by least squares on the felt reports of strictly earlier events of the same region (pseudo-depth 14~km West, 17~km CEUS); the regional bias correction adds the mean residual of earlier events of the region. Risk: share of felt-report places above the issued intensity (certified events). VI miss: share of places that felt MMI VI or more and were issued less, as a mean over the events that each rule decides (all 23 CEUS events for standard CRC and margin 0, the 19 certified ones for GeoCRC; the main text compares rules on these 19). People: median per certified CEUS event within the area issued MMI $\geq$ VI. Source: \texttt{EXP-001/realism\_table.csv}.}\label{tab:S6}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrrr}
\toprule
Predictor & Rule & Risk West & Risk CEUS & CEUS deferred & Spread ($p$) & VI miss West & VI miss CEUS & People CEUS\\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for k, f in (("fire", fire), ("flood", flood), ("eq", quake)):
        (OUT / f"tabS_realism_{k}.tex").write_text(f())
        print("wrote", OUT / f"tabS_realism_{k}.tex")


if __name__ == "__main__":
    main()
