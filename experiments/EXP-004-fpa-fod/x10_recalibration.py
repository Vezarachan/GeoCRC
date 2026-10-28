"""R6 X10: fix the model per region instead of the decision? Recalibrate the XGBoost probability per GACC, then decide.

Mirrors the earthquake control 'regional bias correction + standard CRC'. For every year s from 2003 on and every GACC,
an isotonic regression of the large-fire label on the XGBoost probability (run.fit_predict, trained on 1992-2001) is
fitted on that GACC's fires of 2002 to s - 1 only and applied to its fires of year s (prequential: a year's recalibrated
scores never see its own labels). Isotonic rather than Platt scaling because the miscalibration need not be logistic.
Then, at alpha = 0.25 on GACC-years scored 2015-2024:
  (a) recalibrated probability, default 0.5 cut-off;
  (b) recalibrated probability + standard CRC (one national cut-off, one unit per year, calibration 2003 on);
  (c) recalibrated probability + GeoCRC (one cut-off per GACC), for completeness;
against the main rules on the raw probability (0.5 cut-off, standard CRC, GeoCRC; calibration from 2002 as in run.py).
Units, losses, costs and tests as in realism.py.

    python x10_recalibration.py     (about 5 min; XGBoost refit on 1992-2001)
Outputs (this folder): x10_recalibration_units.csv, x10_recalibration_table.csv, x10_recalibration_gacc.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
import realism as W

ALPHA, RECAL_FROM = 0.25, 2003


def prequential_isotonic(f):
    """Recalibrated probability for fires of years >= RECAL_FROM (NaN before), per GACC, fitted on 2002 .. s - 1."""
    out = np.full(len(f), np.nan)
    y_all = f[R.TARGET].to_numpy(float); p_all = f.p_xgb.to_numpy(); yr = f.FIRE_YEAR.to_numpy(); g_all = f.gacc.to_numpy()
    for g in np.unique(g_all):
        ig = g_all == g
        for s in range(RECAL_FROM, int(yr.max()) + 1):
            fit = ig & (yr >= R.CALIB_FROM) & (yr < s); app = ig & (yr == s)
            if app.any() and fit.sum() > 0:
                iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p_all[fit], y_all[fit])
                out[app] = iso.predict(p_all[app])
    return out


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet").reset_index(drop=True)
    f["p_xgb"] = R.fit_predict(f)
    f["p_rec"] = prequential_isotonic(f)
    W.ALPHA = ALPHA
    U = [W.fixed_rule_units(f, f.p_xgb.to_numpy() >= 0.5, "XGBoost, default 0.5"),
         W.crc_units(f, "p_xgb", "XGBoost"),
         W.fixed_rule_units(f, np.nan_to_num(f.p_rec.to_numpy(), nan=0.0) >= 0.5, "recalibrated per GACC, default 0.5")]
    g = f[(f.FIRE_YEAR <= R.TRAIN[1]) | (f.FIRE_YEAR >= RECAL_FROM)].copy()            # 2002 has no recalibrated score
    g["p_rec"] = g.p_rec.fillna(g.p_xgb)                                               # training years: unused by CRC
    U.append(W.crc_units(g, "p_rec", "recalibrated per GACC"))
    U = pd.concat(U, ignore_index=True)
    U["scheme"] = U.scheme.str.replace("one national CRC", "standard CRC")
    U.to_csv(HERE / "x10_recalibration_units.csv", index=False)
    T = W.table(U)
    T.to_csv(HERE / "x10_recalibration_table.csv", index=False)
    G = U.pivot_table(index="gacc", columns="scheme", values="loss", aggfunc="mean")
    G.to_csv(HERE / "x10_recalibration_gacc.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T[["rule", "pooled_risk", "worst_region", "worst_risk", "above_point", "above_holm", "holm_regions", "sd_between",
             "p_perm", "small_flagged_share", "flagged_per_year", "share_non_informative"]].round(3).to_string(index=False))
    print(G.round(3).to_string())


if __name__ == "__main__":
    main()
