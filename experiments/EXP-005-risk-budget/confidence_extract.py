"""Per-region GeoCRC thresholds next to how well each case's model does on its own, for the draft figure 'the calibrated
threshold is the model's regional confidence' (Xiayin, 2026-10-14). Main alphas and scoring windows of the paper:
  flood  (EXP-003) alpha 0.3, region-years 2007-2018: GeoCRC multiplier m (alert if forecast >= m x model 2-year flow);
         own-skill = share of floods the model warns at face value (1 - loss of 'alert at q2 (uncalibrated)'), and the
         median NSE of the 3-day peak forecast per basin, 2007-2018;
  fire   (EXP-004) alpha 0.25, GACC-years 2015-2024: GeoCRC cut-off c = 1 - lambda (flag if p >= c); own-skill = AUC of
         the XGBoost score (refit exactly as run.py) for large fires, 2015-2024; also the median score of large fires;
  quake  (EXP-001) alpha 0.1, events 2007-2024: GeoCRC margin lambda (issue IPE + lambda, MMI); own-skill = mean
         event residual CDI - IPE and the raw IPE loss (share of places above the IPE). Deferred events have no lambda.
The own-skill measures are descriptive, computed on the scored period; nothing here enters any threshold.
Outputs (this folder): confidence_regions.csv (one row per case x region), confidence_eq_events.csv (one row per event).

    python confidence_extract.py      # about 10 min (wildfire refit)
"""
from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parent / "src"))


def load_run(case):
    d = EXP / case
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"run_{case[:7].replace('-', '')}", d / "run.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.path.remove(str(d))
    return m


def flood():
    R = load_run("EXP-003-flood-lstm")
    U = pd.read_csv(EXP / "EXP-003-flood-lstm" / "units.csv", dtype={"region": str}); U = U[U.wy >= 2007]
    geo = U[(U.scheme == "RegimeCRC (HydroBASINS)") & (U.alpha == 0.3)].groupby("region").agg(threshold=("m", "mean"),
                                                                                              cost=("days", "mean"))
    raw = U[U.scheme == "alert at q2 (uncalibrated)"].groupby("region").loss.mean()
    P = pd.read_parquet(R.DATA / "pred.parquet", columns=["gauge_id", "date", "y_obs", "q_pred"])
    P = P[pd.to_datetime(P.date) >= "2006-10-01"].dropna()
    nse = P.groupby("gauge_id").apply(lambda g: 1 - ((g.y_obs - g.q_pred) ** 2).sum() / ((g.y_obs - g.y_obs.mean()) ** 2).sum())
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str}).set_index("gauge_id")
    med_nse = nse.groupby(B.region.reindex(nse.index)).median()
    out = geo.assign(skill=1 - raw, skill2=med_nse, n=B.region.value_counts()).reset_index()
    return out.assign(case="flood", threshold_name="m", skill_name="floods warned at face value (m = 1)",
                      skill2_name="median NSE of the 3-day peak", cost_name="alert days per basin-year")


def fire():
    from sklearn.metrics import roc_auc_score
    R = load_run("EXP-004-fpa-fod")
    U = pd.read_csv(EXP / "EXP-004-fpa-fod" / "units.csv")
    g = U[(U.scheme == "RegimeCRC (GACC)") & (U.alpha == 0.25) & (U.FIRE_YEAR >= R.SCORE_FROM)]
    geo = g.assign(c=1 - g.lam).groupby("gacc").agg(threshold=("c", "mean"), small=("small_flagged", "sum"))
    f = pd.read_parquet(R.DATA / "fod_features.parquet").reset_index(drop=True)
    f["p"] = R.fit_predict(f)
    s = f[f.FIRE_YEAR >= R.SCORE_FROM]
    auc = s.groupby("gacc").apply(lambda d: roc_auc_score(d[R.TARGET], d.p))
    medp = s[s[R.TARGET]].groupby("gacc").p.median()
    n_small = s[~s[R.TARGET]].groupby("gacc").size()
    out = geo.assign(skill=auc, skill2=medp, cost=geo.small / n_small, n=s.groupby("gacc").size()).drop(columns="small")
    return out.reset_index().rename(columns={"gacc": "region"}).assign(
        case="fire", threshold_name="cut-off", skill_name="AUC 2015-2024", skill2_name="median score of large fires",
        cost_name="share of small fires flagged")


def quake():
    U = pd.read_csv(EXP / "EXP-001-earthquake-ipe" / "units.csv")
    geo = U[U.scheme == "RegimeCRC (NSHM)"][["event", "time", "region", "mag", "place", "r_mean", "lam", "n_past", "status"]]
    raw = U[U.scheme == "Raw IPE (current practice)"].set_index("event").loss
    E = geo.assign(raw_loss=geo.event.map(raw))
    E.to_csv(HERE / "confidence_eq_events.csv", index=False)
    reg = E.groupby("region").agg(threshold=("lam", "mean"), skill=("r_mean", "mean"), skill2=("raw_loss", "mean"),
                                  n=("event", "size"), deferred=("lam", lambda x: int(x.isna().sum()))).reset_index()
    return reg.assign(case="quake", threshold_name="margin (MMI)", skill_name="mean residual CDI - IPE (MMI)",
                      skill2_name="share of places above the raw IPE", cost=np.nan, cost_name="")


def main():
    T = pd.concat([flood(), quake(), fire()], ignore_index=True)
    T.to_csv(HERE / "confidence_regions.csv", index=False)
    pd.set_option("display.width", 220)
    print(T[["case", "region", "n", "threshold", "skill", "skill2", "cost"]].round(3).to_string(index=False))
    for c, d in T.groupby("case"):
        if len(d) > 2:
            print(c, "Spearman threshold vs skill", round(d.threshold.corr(d.skill, method="spearman"), 2),
                  "vs skill2", round(d.threshold.corr(d.skill2, method="spearman"), 2))


if __name__ == "__main__":
    main()
