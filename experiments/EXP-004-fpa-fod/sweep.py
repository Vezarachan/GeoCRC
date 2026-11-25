"""EXP-004 alpha sweep for the cross-case risk-budget figure (EXP-005). Same model, units, curves, grid and schemes as
run.py (R1: Global CRC = one CONUS unit per year, RegimeCRC (GACC), GACC plug-in, national plug-in; CRC with
infeasible='conservative'); only alpha changes. Cost = share of small fires flagged (mean over GACC-years, as before R1)
plus decision units. Output: alpha_sweep.csv (pre-R1 sweep kept as alpha_sweep_preR1.csv).

    python sweep.py [--fine]      (--fine: alpha_sweep_fine.csv, step 0.005)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R
from geocrc import summarise, above_alpha_test

ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
ALPHAS_FINE = tuple(np.round(np.arange(0.05, 0.5001, 0.005), 3))      # R8 B: dense grid for the equal-protection frontier
SHORT = {"RegimeCRC (GACC)": "RegimeCRC", "GACC plug-in": "Regional plug-in"}


def main(fine=False):
    f = pd.read_parquet(R.DATA / "fod_features.parquet")
    f["p"] = R.fit_predict(f)
    memo, orig = {}, R.unit_curves                         # the curves do not depend on alpha: build each kind once

    def cached(g, by, with_big=False):
        k = (tuple(by), with_big)
        if k not in memo:
            memo[k] = orig(g, by, with_big)
        return memo[k]

    R.unit_curves = cached
    U = R.score_all(f, ALPHAS_FINE if fine else ALPHAS)
    rows = []
    for (name, a), u in U.groupby(["scheme", "alpha"], sort=False):
        sm = summarise(u, "audit", "loss", "lam", a, status="status")
        g = u.groupby("audit")
        sm["cost"] = g.cost.mean().reindex(sm.audit).to_numpy()
        sm["eff_target"] = g.eff_target.mean().reindex(sm.audit).to_numpy()
        sm["small_flagged"] = g.small_flagged.sum().reindex(sm.audit).to_numpy()
        sm["small_fires"] = (g.n_fires.sum() - g.n_large.sum()).reindex(sm.audit).to_numpy()
        sm["caught"] = g.caught.sum().reindex(sm.audit).to_numpy(); sm["n_large"] = g.n_large.sum().reindex(sm.audit).to_numpy()
        sm["flagged"] = g.flagged.sum().reindex(sm.audit).to_numpy(); sm["years"] = g.FIRE_YEAR.nunique().reindex(sm.audit).to_numpy()
        sm["p_t_holm"] = above_alpha_test(u, "audit", a).set_index("audit").p_t_holm.reindex(sm.audit).to_numpy()   # one-sided, Holm
        rows.append(sm.assign(case="Wildfire", scheme=SHORT.get(name, name), alpha=a, cost_name="share of small fires flagged"))
    S = pd.concat(rows, ignore_index=True)
    S.to_csv(HERE / ("alpha_sweep_fine.csv" if fine else "alpha_sweep.csv"), index=False)
    print(S.assign(over=S.mean_loss > S.alpha).groupby(["scheme", "alpha"]).agg(over=("over", "sum"), worst=("mean_loss", "max"),
                                                                              cost=("cost", "mean")).round(3).to_string())


if __name__ == "__main__":
    main("--fine" in sys.argv[1:])
