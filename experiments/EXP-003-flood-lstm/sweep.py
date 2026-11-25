"""EXP-003 alpha sweep for the cross-case risk-budget figure (EXP-005). Same counts, rules and schemes as run.py
(R1: Global CRC with the water year as unit, the pre-R1 region-year-unit Global as a sensitivity, RegimeCRC (HydroBASINS),
the regional plug-in baseline, persistence + RegimeCRC); only alpha changes. Risk miss (main): loss = share of floods
not warned 1-3 days ahead, cost = days on alert per basin-year (false alarm ratio also kept); risk far (kept): loss =
false alarm ratio, cost = share of floods not warned. Unit status (certified / non-informative / deferred) per region.

    python sweep.py [--risk miss|far] [--rp 5] [--fine]
Output: alpha_sweep.csv (alpha_sweep_far.csv, *_rp5.csv; --fine: alpha_sweep_fine.csv, step 0.005); the pre-R1 sweep is kept as alpha_sweep_preR1.csv.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R
from geocrc import summarise, above_alpha_test

ALPHAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
ALPHAS_FINE = tuple(np.round(np.arange(0.05, 0.5001, 0.005), 3))      # R8 B: dense grid for the equal-protection frontier
SHORT = {"RegimeCRC (HydroBASINS)": "RegimeCRC", "Regional plug-in (HydroBASINS)": "Regional plug-in",
         "Persistence + RegimeCRC (HydroBASINS)": "Persistence + RegimeCRC"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", choices=("miss", "far"), default="miss")
    ap.add_argument("--rp", type=int, default=2)
    ap.add_argument("--fine", action="store_true", help="dense alpha grid (step 0.005) to alpha_sweep_fine.csv")
    a_ = ap.parse_args(); risk = a_.risk; R.RP = a_.rp
    alphas = ALPHAS_FINE if a_.fine else ALPHAS
    cost, cost_name = ("days", "days on alert per basin-year") if risk == "miss" else ("miss", "share of floods not warned")
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    mult = R.MULTS[risk]
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], mult)
    Tp, *arr_p = R.basin_years(P, B[["gauge_id", "region"]], mult, predictor="persistence")
    out = R.score_schemes(T, (AL, FA, MI, AD), Tp, arr_p, alphas, risk)
    rows = []
    for u in out:
        name, a = u.scheme.iloc[0], u.alpha.iloc[0]
        sm = summarise(u, "audit", "loss", "lam", a, status="status")
        g = u.groupby("audit")
        sm["cost"] = g[cost].mean().reindex(sm.audit).to_numpy()
        sm["far"] = g.far.mean().reindex(sm.audit).to_numpy()
        sm["eff_target"] = g.eff_target.mean().reindex(sm.audit).to_numpy()
        sm["grid_end"] = g.trivial.sum().reindex(sm.audit).to_numpy()
        sm["p_t_holm"] = above_alpha_test(u, "audit", a).set_index("audit").p_t_holm.reindex(sm.audit).to_numpy()   # one-sided, Holm
        rows.append(sm.assign(case="Flood alerts (GeoAI)", scheme=SHORT.get(name, name), alpha=a, cost_name=cost_name))
    S = pd.concat(rows, ignore_index=True)
    S.to_csv(HERE / f"alpha_sweep{'' if risk == 'miss' else '_far'}{'' if R.RP == 2 else f'_rp{R.RP}'}{'_fine' if a_.fine else ''}.csv", index=False)
    print(S.assign(over=S.mean_loss > S.alpha, sig=S.ci_lo > S.alpha).groupby(["scheme", "alpha"]).agg(
        over=("over", "sum"), sig=("sig", "sum"), worst=("mean_loss", "max"), cost=("cost", "mean"),
        non_inf=("share_non_informative", "mean"), deferred=("share_deferred", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
