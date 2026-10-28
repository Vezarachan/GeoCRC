"""R1 FI7 sensitivities for the large-fire flag (same schemes as run.py, alpha 0.1-0.3):
  label lag   calibrate on FIRE_YEAR <= y - 2 (a year's final sizes are taken as known one year later);
  no agency   predictor retrained on 1992-2001 without NWCG_REPORTING_AGENCY and OWNER_DESCR (same XGBoost settings),
              to check leakage through the reporting pathway.
Output: fi7_sensitivity.csv (scheme x alpha: pooled and worst-GACC risk, GACCs above alpha, cost, status shares).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet")
    f["p"] = R.fit_predict(f)
    out = []
    U = R.score_all(f, R.ALPHAS, lag=1)
    S = R.summary_table(U); Bt, _ = R.baseline_tables(U, S)
    out.append(Bt.assign(variant="label lag (calibrate on <= y-2)"))
    cat = R.CAT
    R.CAT = []
    f["p"] = R.fit_predict(f)
    R.CAT = cat
    U = R.score_all(f, R.ALPHAS)
    S = R.summary_table(U); Bt, _ = R.baseline_tables(U, S)
    out.append(Bt.assign(variant="no reporting agency / owner features"))
    T = pd.concat(out, ignore_index=True)
    T.to_csv(HERE / "fi7_sensitivity.csv", index=False)
    pd.set_option("display.width", 250)
    print(T[["variant", "scheme", "alpha", "pooled_risk", "worst_region", "worst_risk", "above_point", "above_holm",
             "small_flagged_share", "lift", "share_non_informative"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
