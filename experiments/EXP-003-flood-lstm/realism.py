"""EXP-003 realism check F-R1 (R3, advisor 2026-10-14): operational-style threshold policies on the LSTM forecast.

Same LSTM forecast (highest flow of days t+1..t+3), flood definition (observed flow >= observed 2-year flow), regions,
alpha = 0.3, calibration from water year 1998 strictly time-forward, scored 2007-2018, infeasible = 'conservative'. Three
threshold scales, each with three rules (uncalibrated at m = 1, one national CRC, GeoCRC = one m per HydroBASINS region):
  model 2-year   alert if forecast >= m x the model's own 2-year flow (median annual maximum of its forecasts, WY 1982-1997),
                 the return-period threshold of GloFAS / Nearing et al. (2024); the paper's main rule (uncalibrated row =
                 the former 'No calibration');
  model 5-year   alert if forecast >= m x the model's own 5-year flow (log-Pearson III of the forecast annual maxima,
                 1982-1997);
  stage-style    alert if forecast >= m x the observed 2-year flow (a fixed flood level per gauge, as NWS flood stages).
Calibration units, loss curves and audit come from run.py (only the per-basin scale changes).

Outputs (this folder): realism_units.csv, realism_table.csv. Log: <data root>/caravan/logs/realism_out.txt.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
from regimecrc import time_forward, above_alpha_test, between_region_test, has_loss

ALPHA = 0.3
_orig_q2 = R.q2_of


def scale_fn(kind):
    """q2_of replacement: returns (observed 2-year flow = flood level, alert scale of the policy)."""
    def f(g, wy, years=R.TRAIN_WY, min_years=10):
        q2, q2p = _orig_q2(g, wy, years, min_years)
        if kind == "model2" or not np.isfinite(q2):
            return q2, q2p
        if kind == "obs2":
            return q2, q2
        tr = (wy >= years[0]) & (wy <= years[1])                       # model 5-year: LP3 of the forecast annual maxima
        a = g[tr].groupby(wy[tr]).agg(p=("q_pred", "max"), n=("q_obs", "count"))
        a = a[a.n >= 300]
        return q2, (R.lp3(a.p, 5) if len(a) >= min_years else np.nan)
    return f


POLICIES = (("model2", "model's 2-year flow (GloFAS-style)"), ("model5", "model's 5-year flow"),
            ("obs2", "observed 2-year flow (stage-style)"))


def run_policy(P, B, kind, label):
    R.q2_of = scale_fn(kind)
    mult = R.MULTS["miss"]
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], mult)
    R.q2_of = _orig_q2
    Rg, Rc, Ri = R.pool(T, AL, FA, MI, ["region", "wy"], "miss")
    Y, Yc, Yi = R.pool(T, AL, FA, MI, ["wy"], "miss")
    scR, scY = (Rg.wy >= R.CALIB_FROM).to_numpy(), (Y.wy >= R.CALIB_FROM).to_numpy()
    calR, calY = scR & has_loss(Rc), scY & has_loss(Yc)                  # R6 X1: only units with floods calibrate
    out = [R.audit(T, AL, FA, MI, AD, np.full(len(T), R.k_at(mult, 1.0)), f"{label}, uncalibrated (m = 1)", "miss")]
    lam, _ = time_forward(Y.wy.to_numpy(), np.full(len(Y), "ALL", object), Yc, R.GRID, ALPHA, calib=calY, score=scY,
                          infeasible="conservative")
    lam_y = dict(zip(Y.wy, lam)); kb = np.array([R.k_of(lam_y.get(w, np.nan))[0] for w in T.wy])
    out.append(R.audit(T, AL, FA, MI, AD, kb, f"{label} + one national CRC", "miss"))
    lam, _ = time_forward(Rg.wy.to_numpy(), Rg.region.to_numpy(), Rc, R.GRID, ALPHA, calib=calR, score=scR, infeasible="conservative")
    out.append(R.audit(T, AL, FA, MI, AD, R.kb_from(lam, Ri, len(T)), f"{label} + GeoCRC", "miss"))
    print(f"{label}: {T.gauge_id.nunique()} basins", flush=True)
    return pd.concat(out, ignore_index=True)


def table(U):
    rows = []
    for name, d in U.groupby("scheme", sort=False):
        t = above_alpha_test(d, "region", ALPHA)
        b = between_region_test(d, "region", "wy", n_perm=4999)
        reg = d.groupby("region").loss.mean()
        rows.append(dict(rule=name, pooled_risk=d.loss.mean(), worst_region=reg.idxmax(), worst_risk=reg.max(),
                         above_point=int((reg > ALPHA).sum()), above_holm=int((t.p_t_holm < 0.05).sum()),
                         holm_regions=", ".join(t.loc[t.p_t_holm < 0.05, "region"].astype(str)), sd_between=b["sd_between"],
                         p_perm=b["p_perm"], alert_days=d.days.mean(), share_deferred=(d.status == "deferred").mean(),
                         share_non_informative=(d.status == "non_informative").mean()))
    return pd.DataFrame(rows)


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    U = pd.concat([run_policy(P, B, k, lab) for k, lab in POLICIES], ignore_index=True)
    U.to_csv(HERE / "realism_units.csv", index=False)
    T = table(U)
    T.to_csv(HERE / "realism_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T.drop(columns=["holm_regions"]).round(3).to_string(index=False))
    print(T[["rule", "holm_regions"]].to_string(index=False))
    per = U[U.scheme.str.contains("uncalibrated")].pivot_table(index="region", columns="scheme", values=["loss", "days"], aggfunc="mean")
    print(per.round(3).to_string())


if __name__ == "__main__":
    main()
