"""EXP-001 alpha sweep for the cross-case risk-budget figure (EXP-005). R1 primary design (run.r1_event_units): every
event one unit, region of its epicentre (NSHM 2018), scored 2007-2024; schemes Global CRC, RegimeCRC (NSHM), regional
plug-in, regional bias correction + Global CRC (the AW07 CEUS-coefficient control is off: coefficients unverified). Cost = mean
margin (MMI units) of acting units, plus the certified area at MMI >= VI (decision units). Only alpha changes.
Output: alpha_sweep.csv and eq3_certified_events_sweep.csv (pre-R1 sweep kept as alpha_sweep_preR1.csv).
"""
import sys
from pathlib import Path
import pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R
from regimecrc import summarise, above_alpha_test

ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
SHORT = {"RegimeCRC (NSHM)": "RegimeCRC", "Regional plug-in (NSHM)": "Regional plug-in"}


def main():
    b = R.load()
    U, bR, pred = R.r1_event_units(b, ALPHAS)
    U = U[U.alpha.notna()]
    A = R.decision_and_area(U, bR, pred, out="eq3_certified_events_sweep.csv").rename(columns={"region": "audit"})   # R2-EQ2
    rows = []
    for (name, a), u in U.groupby(["scheme", "alpha"], sort=False):
        s = summarise(u, "audit", "loss", "lam", a, status="status").rename(columns={"mean_threshold": "cost"})
        s["eff_target"] = u.groupby("audit").eff_target.mean().reindex(s.audit).to_numpy()
        s["p_t_holm"] = above_alpha_test(u, "audit", a).set_index("audit").p_t_holm.reindex(s.audit).to_numpy()
        s = s.merge(A[(A.scheme == name) & (A.alpha == a)][["audit", "area6_total_km2", "area6_mean_km2", "miss_cdi6", "miss_cdi5"]],
                    on="audit", how="left")
        rows.append(s.assign(case="Earthquake", scheme=SHORT.get(name, name), alpha=a, cost_name="mean margin (MMI)"))
    S = pd.concat(rows, ignore_index=True)
    S.to_csv(HERE / "alpha_sweep.csv", index=False)
    print(S[["scheme", "alpha", "audit", "units", "deferred", "mean_loss", "cost", "area6_mean_km2", "p_t_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
