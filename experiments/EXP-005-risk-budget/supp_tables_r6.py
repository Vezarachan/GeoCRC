"""Supplementary tables added for the R6 experiment tasks (2026-10-28).

  tabS_frontier.tex  X7: cost at equal worst-region risk (0.2, 0.3), from frontier_R1.csv (figures.frontier)
  tabS_maup.tex      X5: calibration level x audit level, flood, from EXP-003 x5_maup_table.csv
  tabS_trend.tex     X11: losses over the scored years, from x11_time_trend.csv

    python supp_tables_r6.py
Outputs: manuscript/tables/tabS_{frontier,maup,trend}.tex
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP.parent / "manuscript" / "tables"


def frontier():
    F = pd.read_csv(HERE / "frontier_R1.csv")
    cases = (("Flood alerts (LSTM)", "Flood (alert days per basin-year)", "{:.0f}", ("Persistence + RegimeCRC", "persistence + GeoCRC")),
             ("Wildfire (XGBoost)", "Wildfire (share of small fires flagged)", "{:.2f}", None),
             ("Earthquake (IPE)", "Earthquake (margin, MMI)", "{:.2f}", ("Regional bias correction + Global CRC",
                                                                         "bias correction + standard CRC")))
    rows = []
    for case, title, f, other in cases:
        for k, lv in enumerate((0.2, 0.3)):
            r = F[(F.case == case) & np.isclose(F.worst_level, lv)].iloc[0]
            o = f"{f.format(r[other[0]])} ({other[1]})" if other else "--"
            rows.append(f"{title if k == 0 else ''} & {lv:g} & {f.format(r['Global CRC'])} & {f.format(r['RegimeCRC'])} & "
                        f"{f.format(r['Regional plug-in'])} & {o}\\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    return "\n".join([r"\begin{table}[ht]", r"\centering\small",
                      r"\caption{Cost at equal protection of the worst region. For each rule, the tolerance is varied until the worst region's mean loss reaches the given level, and the cost at that point is read off by linear interpolation over the tolerance sweep (Table~\ref{tab:S3}). Source: \texttt{EXP-005/frontier\_R1.csv}.}\label{tab:Sfrontier}",
                      r"\begin{tabular}{lrrrrl}", r"\toprule",
                      r"Case (cost) & Worst region & Standard CRC & GeoCRC & Regional plug-in & Other \\", r"\midrule"]
                     + rows + [r"\end{tabular}", r"\end{table}"]) + "\n"


def maup():
    X = pd.read_csv(EXP / "EXP-003-flood-lstm" / "x5_maup_table.csv")
    lab = {"standard CRC": "Standard CRC (one setting)", "GeoCRC at L2": "GeoCRC, level 2 (8 regions)",
           "GeoCRC at L3": "GeoCRC, level 3 (17 regions; main)", "GeoCRC at L4": "GeoCRC, level 4 (48 regions)"}
    rows = []
    for rule, d in X.groupby("rule", sort=False):
        d = d.set_index("audit_level")
        cells = [f"{int(d.loc[a, 'above_point'])} / {int(d.loc[a, 'above_holm'])} ({d.loc[a, 'worst']:.2f})" for a in ("L2", "L3", "L4")]
        r = d.iloc[0]
        rows.append(f"{lab[rule]} & " + " & ".join(cells) + f" & {r.share_deferred:.2f} / {r.share_non_informative:.2f} & {r.alert_days:.1f}\\\\")
    return "\n".join([r"\begin{table}[ht]", r"\centering\small",
                      r"\caption{Scale and zoning, flood case ($\alpha=0.3$, water years 2007--2018). Rows: the HydroBASINS level at which GeoCRC is calibrated. Columns: the level at which the losses are audited (8, 17 and 48 regions). Cells: regions above $\alpha$ by point estimate / by the one-sided Holm-adjusted test (worst regional mean). Deferred / non-informative: shares of calibration units. Alert days per basin-year as in the main text. Level-4 polygons with fewer than ten study basins (256 of 1,207 basins) are merged within their level-3 region. Source: \texttt{EXP-003/x5\_maup\_table.csv}.}\label{tab:Smaup}",
                      r"\begin{tabular}{lccccr}", r"\toprule",
                      r" & \multicolumn{3}{c}{Audited at level} & & \\", r"Calibrated & 2 & 3 & 4 & Deferred / non-inf. & Alert days \\",
                      r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def trend():
    T = pd.read_csv(HERE / "x11_time_trend.csv")
    rows = [f"{r.case} & {r.rule} & {r.years} & {r.units} & {r.early:.3f} & {r.late:.3f} & {r.slope_per_year:+.4f} & "
            f"{'$<$0.001' if r.p_perm < 0.001 else f'{r.p_perm:.3f}'}\\\\" for r in T.itertuples()]
    return "\n".join([r"\begin{table}[ht]", r"\centering\small",
                      r"\caption{Losses over the scored years. Early / late: mean unit loss in the first and second half of the decided units in time. Slope: change of the unit loss per year with region fixed effects; $p$: years permuted within each region (2,000 draws), two-sided. Units without a loss are left out. Source: \texttt{EXP-005/x11\_time\_trend.csv}.}\label{tab:Strend}",
                      r"\begin{tabular}{llcrrrrr}", r"\toprule", r"Case & Rule & Years & Units & Early & Late & Slope & $p$ \\", r"\midrule"]
                     + rows + [r"\bottomrule", r"\end{tabular}", r"\end{table}"]) + "\n"


def main():
    for name, f in (("frontier", frontier), ("maup", maup), ("trend", trend)):
        (OUT / f"tabS_{name}.tex").write_text(f())
        print(f"wrote tabS_{name}.tex")


if __name__ == "__main__":
    main()
