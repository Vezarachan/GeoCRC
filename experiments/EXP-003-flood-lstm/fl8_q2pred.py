"""R1 FL8 (part 1): q2pred, the model-climatology 2-year level that scales every alert cut-off, is the median annual maximum
of the LSTM's forecasts in its own training water years 1982-1997 (in-sample). The CRC schemes calibrate the multiplier
m on later years, so q2pred only sets each basin's scale; the uncalibrated reference 'alert at q2' (m = 1) uses it
directly. Here q2pred is recomputed from the out-of-sample forecasts of water years 1998-2006 (after training, before the
first scored year; forecasts only, no observed flood labels), and the m = 1 reference is scored with both versions.
Part 2 of FL8 (basin-years without observations) is `run.py --obs-only`.
Output: fl8_q2pred.csv (per region, m = 1: share of floods not warned and days on alert per basin-year, both versions)
and fl8_q2pred_basins.csv (per basin: both q2pred values).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R

OOS = (1998, 2006)
_q2_in = R.q2_of


def q2_oos(g, wy, years=R.TRAIN_WY, min_years=10):
    q2, _ = _q2_in(g, wy, years, min_years)
    m = (wy >= OOS[0]) & (wy <= OOS[1])
    a = g[m].groupby(wy[m]).q_pred.max()
    return q2, (float(a.median()) if len(a) >= 5 else np.nan)


def m1(P, B, q2fun, name):
    R.q2_of = q2fun
    T, AL, FA, MI, AD = R.basin_years(P, B, np.array([1.0]))
    R.q2_of = _q2_in
    u = R.audit(T, AL, FA, MI, AD, np.zeros(len(T), int), name, "miss")
    return u


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})[["gauge_id", "region"]]
    q = []
    for gid, g in P.groupby("gauge_id", sort=False):
        wy = R.water_year(g.date)
        q.append((gid, _q2_in(g, wy)[1], q2_oos(g, wy)[1]))
    Q = pd.DataFrame(q, columns=["gauge_id", "q2pred_in", "q2pred_oos"]).merge(B, on="gauge_id")
    Q["ratio"] = Q.q2pred_oos / Q.q2pred_in
    Q.to_csv(HERE / "fl8_q2pred_basins.csv", index=False)
    print(f"q2pred out-of-sample / in-sample: median {Q.ratio.median():.3f}, IQR {Q.ratio.quantile(.25):.3f}-{Q.ratio.quantile(.75):.3f}, "
          f"5-95% {Q.ratio.quantile(.05):.3f}-{Q.ratio.quantile(.95):.3f}")
    U = pd.concat([m1(P, B, _q2_in, "alert at q2 (in-sample q2pred, as run.py)"),
                   m1(P, B, q2_oos, "alert at q2 (q2pred from 1998-2006 forecasts)")], ignore_index=True)
    S = U.groupby(["scheme", "region"]).agg(region_years=("loss", "size"), miss=("loss", "mean"), days=("days", "mean")).reset_index()
    tot = U.groupby("scheme").agg(miss=("loss", "mean"), days=("days", "mean")).reset_index().assign(region="ALL")
    S = pd.concat([S, tot], ignore_index=True)
    S.to_csv(HERE / "fl8_q2pred.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.pivot_table(index="region", columns="scheme", values=["miss", "days"]).round(3).to_string())


if __name__ == "__main__":
    main()
