"""R6 X6 (R2-S5c, R5 A4): what a short history costs.

Flood (alpha = 0.3, after R6 X1): for each scored water year, each region calibrates GeoCRC on only its last k earlier
region-years with floods (k = 3, 5, 9, 15, all; calibration from 1998, strictly earlier years). With n units the rule
must reach the effective target alpha_n = alpha - (1 - alpha) / n on the past units (B = 1), so a short history makes
it cautious; below the floor (3 units at alpha 0.3) it defers. Reported against k: pooled and worst-region loss, regions
above alpha (point estimate and one-sided t test with Holm), shares of deferred and non-informative region-years, alert
days per basin-year, and the mean effective target.

Earthquake panel (no re-run): CEUS events under GeoCRC (EXP-001 units.csv, alpha 0.1): margin, loss and effective
target against the number of earlier CEUS events.

    python x6_short_history.py
Outputs (this folder): x6_short_history.csv (flood, per k), x6_short_history_units.csv (flood region-years per k).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
from regimecrc import threshold, above_alpha_test, has_loss, effective_target

ALPHA, KS = 0.3, (3, 5, 9, 15, None)


def last_k(Rg, Rc, alpha, k):
    """Threshold per region-year from the region's last k earlier region-years with floods (all if k is None)."""
    t, reg = Rg.wy.to_numpy(), Rg.region.to_numpy()
    calib = (t >= R.CALIB_FROM) & has_loss(Rc)
    lam, n_used = np.full(len(t), np.nan), np.zeros(len(t), int)
    for u in np.where(t >= R.CALIB_FROM)[0]:
        past = np.where(calib & (t < t[u]) & (reg == reg[u]))[0]
        if k is not None:
            past = past[np.argsort(t[past])][-k:]
        n_used[u] = len(past)
        lam[u] = threshold(Rc[past], R.GRID, alpha, infeasible="conservative")
    return lam, n_used


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], R.MULTS["miss"])
    Rg, Rc, Ri = R.pool(T, AL, FA, MI, ["region", "wy"], "miss")
    rows, units = [], []
    for k in KS:
        lam, n_used = last_k(Rg, Rc, ALPHA, k)
        u = R.audit(T, AL, FA, MI, AD, R.kb_from(lam, Ri, len(T)), f"last {k or 'all'}", "miss")
        u = u.merge(Rg[["region", "wy"]].assign(n_used=n_used), on=["region", "wy"])
        u["eff_target"] = effective_target(ALPHA, u.n_used)
        units.append(u.assign(k=k or 0))
        reg = u.groupby("region").loss.mean()
        t = above_alpha_test(u, "region", ALPHA)
        rows.append(dict(k=k or "all", n_mean=u.n_used.mean(), n_min=int(u.n_used.min()), n_max=int(u.n_used.max()),
                         eff_target_mean=float(np.nanmean(np.where(u.n_used > 0, u.eff_target, np.nan))),
                         pooled=u.loss.mean(), worst=reg.max(), worst_region=reg.idxmax(), above_point=int((reg > ALPHA).sum()),
                         above_holm=int((t.p_t_holm < 0.05).sum()), share_deferred=(u.status == "deferred").mean(),
                         share_non_informative=(u.status == "non_informative").mean(), alert_days=u.days.mean()))
    X = pd.DataFrame(rows)
    X.to_csv(HERE / "x6_short_history.csv", index=False)
    pd.concat(units, ignore_index=True).to_csv(HERE / "x6_short_history_units.csv", index=False)
    pd.set_option("display.width", 220)
    print(X.round(3).to_string(index=False))
    E = pd.read_csv(HERE.parent / "EXP-001-earthquake-ipe" / "units.csv")
    c = E[(E.scheme == "RegimeCRC (NSHM)") & (E.region == "CEUS") & np.isclose(E.alpha, 0.1)]
    print(c[["time", "n_past", "eff_target", "lam", "loss", "status"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
