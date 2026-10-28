"""Supplementary tables for the manuscript, written as LaTeX fragments from the case alpha sweeps.

S2: per region at the main-text alpha, mean loss with its time-clustered 95% interval and the Holm-adjusted one-sided
    p value against alpha, for standard CRC ('Global CRC' in the CSVs), GeoCRC ('RegimeCRC') and the regional plug-in.
S3: alpha sweep: regions above alpha (point estimate / Holm), pooled cost and share of deferred or non-informative units.

Inputs: experiments/EXP-00{3,4,1}/alpha_sweep.csv. Outputs: manuscript/tables/tabS2_regions.tex, tabS3_sweep.tex.

    python supp_tables.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "manuscript" / "tables"
FLOOD = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie", "7030008720": "California",
         "7030014930": "Columbia", "7030073620": "Great Basin", "7030008710": "Colorado River", "7030049270": "Rio Grande",
         "7030022240": "Nelson-Saskatchewan", "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri",
         "7030046750": "Lower Mississippi", "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence",
         "7030038340": "US Northeast", "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
FIRE = {"EACC": "Eastern Area", "GBCC": "Great Basin", "NRCC": "Northern Rockies", "NWCC": "Northwest", "ONCC": "Northern California",
        "OSCC": "Southern California", "RMCC": "Rocky Mountain", "SACC": "Southern Area", "SWCC": "Southwest"}
CASES = [("Flood alerts", "EXP-003-flood-lstm", 0.3, FLOOD, "alert days per basin-year", "{:.1f}"),
         ("Wildfire flags", "EXP-004-fpa-fod", 0.25, FIRE, "share of small fires flagged", "{:.2f}"),
         ("Earthquake intensity", "EXP-001-earthquake-ipe", 0.1, {}, "margin (MMI)", "{:.2f}")]
RULES = [("Global CRC", "Global"), ("RegimeCRC", "RegimeCRC"), ("Regional plug-in", "Plug-in")]


def load(folder):
    S = pd.read_csv(ROOT / "experiments" / folder / "alpha_sweep.csv", dtype={"audit": str})
    return S


def fmt_p(p):
    return "--" if not np.isfinite(p) else ("$<$0.001" if p < 0.001 else f"{p:.3f}")


def table_regions():
    lines = [r"\begin{longtable}{l" + "rr" * 3 + "}",
             r"\caption{Mean loss per region at the main-text tolerance with its time-clustered 95\% interval, and the Holm-adjusted "
             r"one-sided $p$ value of a $t$ test against $\alpha$. Bold: Holm $p<0.05$ (the region fails).}\label{tab:S2}\\",
             r"\toprule", r" & \multicolumn{2}{c}{Standard CRC} & \multicolumn{2}{c}{GeoCRC} & \multicolumn{2}{c}{Regional plug-in}\\",
             r"Region & loss [95\% CI] & $p_{\mathrm{Holm}}$ & loss [95\% CI] & $p_{\mathrm{Holm}}$ & loss [95\% CI] & $p_{\mathrm{Holm}}$\\",
             r"\midrule\endhead"]
    for title, folder, a, names, *_ in CASES:
        S = load(folder); S = S[np.isclose(S.alpha, a)]
        regs = [r for r in S[S.scheme == "Global CRC"].sort_values("mean_loss", ascending=False).audit if r != "ALL"]
        lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{title}}}, $\alpha={a:g}$}}\\")
        for r in regs:
            cells = []
            for sch, _ in RULES:
                row = S[(S.scheme == sch) & (S.audit == r)]
                if row.empty:
                    cells += ["--", "--"]; continue
                row = row.iloc[0]
                txt = f"{row.mean_loss:.3f} [{row.ci_lo:.2f}, {row.ci_hi:.2f}]"
                p = row.p_t_holm
                cells += [rf"\textbf{{{txt}}}" if p < 0.05 else txt, fmt_p(p)]
            lines.append(names.get(r, r) + " & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{longtable}")
    (OUT / "tabS2_regions.tex").write_text("\n".join(lines) + "\n")


def table_sweep():
    lines = [r"\begin{longtable}{lr" + "rrr" * 2 + "}",
             r"\caption{Tolerance sweep. Regions above $\alpha$ by point estimate and by the Holm-adjusted test (point / Holm), "
             r"unit-weighted mean cost, and for GeoCRC the share of scored units that were deferred or certified only by the most "
             r"cautious action.}\label{tab:S3}\\",
             r"\toprule", r" & & \multicolumn{2}{c}{Standard CRC} & \multicolumn{4}{c}{GeoCRC}\\",
             r"Case (cost) & $\alpha$ & above & cost & above & cost & deferred & non-inform.\\", r"\midrule\endhead"]
    for title, folder, _, names, cost_name, cf in CASES:
        S = load(folder); S = S[S.audit != "ALL"]
        for k, (a, d) in enumerate(S.groupby("alpha")):
            cells = []
            for sch in ("Global CRC", "RegimeCRC"):
                x = d[d.scheme == sch]
                above = f"{int((x.mean_loss > a).sum())} / {int((x.p_t_holm < 0.05).sum())}"
                ok = np.isfinite(x.cost.to_numpy(float))                  # regions with every unit deferred have no cost
                cost = np.average(x.cost[ok], weights=x.units[ok])
                cells += [above, cf.format(cost)]
                if sch == "RegimeCRC":
                    w = x.units
                    cells += [f"{np.average(x.share_deferred, weights=w):.2f}", f"{np.average(x.share_non_informative, weights=w):.2f}"]
            head = f"{title} ({cost_name})" if k == 0 else ""
            lines.append(f"{head} & {a:g} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{longtable}")
    (OUT / "tabS3_sweep.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    table_regions(); table_sweep()
    print("  wrote", *[p.name for p in sorted(OUT.glob("tabS*.tex"))])


if __name__ == "__main__":
    main()
