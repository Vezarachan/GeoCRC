"""R1 C8: the 'current practice' row for the large-fire flag: the classifier's default cut-off, flag a fire when p >= 0.5
(lambda = 0.5 in run.py's notation), with no calibration. Same predictor (run.fit_predict) and scored GACC-years
(2015-2024) as run.py. Per GACC and for CONUS: mean loss over years (share of large fires not flagged), share of small
fires flagged, fires flagged and large fires caught per year, precision and lift.
Output: c8_default_cutoff.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R

CUT = 0.5


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet")
    f["p"] = R.fit_predict(f)
    s = f[f.FIRE_YEAR >= R.SCORE_FROM].assign(flag=lambda d: d.p >= CUT)
    rows = []
    for name, d in list(s.groupby("gacc")) + [("ALL", s)]:
        big = d[d[R.TARGET]]
        per_year = big.groupby("FIRE_YEAR").flag.mean()                  # loss of a unit = share of large fires not flagged
        loss = 1 - (per_year if name != "ALL" else big.groupby(["gacc", "FIRE_YEAR"]).flag.mean())
        yrs = d.FIRE_YEAR.nunique()
        prec = d.flag.sum() and d[R.TARGET][d.flag].mean()
        rows.append(dict(scheme="Default 0.5 cut-off (current practice)", audit=name, units=len(loss), mean_loss=float(loss.mean()),
                         small_flagged_share=float(d.flag[~d[R.TARGET]].mean()), flagged_per_year=d.flag.sum() / yrs,
                         caught_per_year=big.flag.sum() / yrs, large_per_year=len(big) / yrs, precision=float(prec),
                         lift=float(prec / d[R.TARGET].mean()) if d.flag.sum() else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / "c8_default_cutoff.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
