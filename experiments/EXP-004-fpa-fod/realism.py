"""EXP-004 realism checks (R3, advisor 2026-10-14): W-R1 and W-R2.

W-R1  NFDRS-style fire-danger rule as the current-practice reference: flag a new fire if its day-before Energy Release
      Component (gridMET `erc`, already a feature) is >= the q-th percentile of its GACC's ERC climatology. Main q = 90
      (Forest Service staffing breakpoint); sensitivity q = 97 (Forest Service) and q = 80 / 95 (Department of the
      Interior). Climatology = the day-before ERC at the locations of all fires discovered in the GACC in the training
      years 1992-2001 (no labels used). Fixed rule, no risk target.
W-R2  ERC as the predictor under CRC: score = ERC (higher flags), mapped to [0, 1] by its pooled empirical CDF in
      1992-2001 (a fixed monotone map, so cut-offs are ERC values); one national CRC vs GeoCRC (one cut-off per GACC) at
      alpha = 0.25 with the units, windows and code path of run.py (GACC-years scored 2015-2024, calibration on 2002+
      strictly earlier years, infeasible = 'conservative', deferral below B/alpha - 1).
Reference rows: the XGBoost predictor of run.py (refit identically) with its uncalibrated 0.5 cut-off, one national CRC
and GeoCRC. Fires without ERC can never be flagged by an ERC rule (they count as not flagged; reported).

Outputs (this folder): realism_units.csv (one row per rule x GACC-year), realism_table.csv (supplementary table).
Run: python realism.py (about 10 min; XGBoost refit on 1992-2001).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
from regimecrc import above_alpha_test, between_region_test, min_units

ALPHA = 0.25
QS = (80, 90, 95, 97)


def fixed_rule_units(f, flag, name):
    """Loss and cost per scored GACC-year for a fixed flag vector (same unit set as run.unit_curves)."""
    rows = []
    for (g, y), d in f[f.FIRE_YEAR >= R.SCORE_FROM].groupby(["gacc", "FIRE_YEAR"]):
        big = d[R.TARGET].to_numpy(bool)
        if big.sum() == 0:
            continue
        fl = flag[d.index.to_numpy()]
        rows.append(dict(gacc=g, FIRE_YEAR=y, n_large=int(big.sum()), n_fires=len(d), loss=1 - fl[big].mean(),
                         cost=fl[~big].mean(), caught=int(fl[big].sum()), small_flagged=int(fl[~big].sum()),
                         flagged=int(fl.sum()), status="fixed", scheme=name, audit=g))
    return pd.DataFrame(rows)


def crc_units(f, score_col, label):
    """One national CRC and GeoCRC (GACC) at ALPHA on the score in `score_col` (in [0, 1], higher flags)."""
    g = f.assign(p=f[score_col])
    curves = R.unit_curves(g, ["gacc", "FIRE_YEAR"], with_big=True)
    R.ALPHA = ALPHA
    out = [R.run_scheme(g, "national", "crc", "conservative", 0, curves).assign(scheme=f"{label} + one national CRC"),
           R.run_scheme(g, "GACC", "crc", "conservative", 0, curves).assign(scheme=f"{label} + GeoCRC")]
    R.ALPHA = 0.10
    return pd.concat(out, ignore_index=True)


def table(U):
    rows = []
    for name, d in U.groupby("scheme", sort=False):
        t = above_alpha_test(d, "gacc", ALPHA)
        b = between_region_test(d, "gacc", "FIRE_YEAR", n_perm=4999)
        reg = d.groupby("gacc").loss.mean()
        yrs = d.FIRE_YEAR.nunique()
        rows.append(dict(rule=name, pooled_risk=d.loss.mean(), worst_region=reg.idxmax(), worst_risk=reg.max(),
                         above_point=int((reg > ALPHA).sum()), above_holm=int((t.p_t_holm < 0.05).sum()),
                         holm_regions=", ".join(t.loc[t.p_t_holm < 0.05, "gacc"]), sd_between=b["sd_between"], p_perm=b["p_perm"],
                         small_flagged_share=d.small_flagged.sum() / (d.n_fires - d.n_large).sum(),
                         flagged_per_year=d.flagged.sum() / yrs, small_flagged_per_year=d.small_flagged.sum() / yrs,
                         caught_per_year=d.caught.sum() / yrs, large_per_year=d.n_large.sum() / yrs,
                         share_deferred=(d.status == "deferred").mean(), share_non_informative=(d.status == "non_informative").mean()))
    return pd.DataFrame(rows)


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet").reset_index(drop=True)
    tr = f.FIRE_YEAR.between(*R.TRAIN)
    print(f"{len(f):,} fires; ERC missing for {f.erc.isna().sum():,} ({f.erc.isna().mean():.2%}); "
          f"scored 2015-2024 with ERC missing: {f.erc[f.FIRE_YEAR >= R.SCORE_FROM].isna().sum():,}; CRC floor {min_units(ALPHA)}", flush=True)
    # W-R1: GACC ERC climatology from the training years (day-before ERC at the fires' locations; no labels)
    clim = f[tr].groupby("gacc").erc.quantile([q / 100 for q in QS]).unstack()
    clim.columns = [f"p{q}" for q in QS]
    clim.to_csv(HERE / "realism_erc_percentiles.csv")
    print("GACC ERC percentiles (1992-2001):\n", clim.round(1).to_string(), flush=True)
    U = []
    for q in QS:
        thr = f.gacc.map(clim[f"p{q}"]).to_numpy()
        flag = (f.erc.to_numpy() >= thr) & np.isfinite(f.erc.to_numpy())
        U.append(fixed_rule_units(f, flag, f"ERC >= GACC {q}th percentile (NFDRS-style)"))
    # W-R2: ERC as the score under CRC (fixed pooled CDF from the training years; missing ERC never flags)
    ref = np.sort(f.erc[tr].dropna().to_numpy())
    f["p_erc"] = np.where(f.erc.notna(), np.searchsorted(ref, f.erc.fillna(-1).to_numpy(), side="right") / len(ref), 0.0)
    U.append(crc_units(f, "p_erc", "ERC"))
    # reference: the XGBoost predictor of run.py (same fit), with its 0.5 default, one national CRC and GeoCRC
    f["p_xgb"] = R.fit_predict(f)
    U.append(fixed_rule_units(f, f.p_xgb.to_numpy() >= 0.5, "XGBoost, uncalibrated default (0.5)"))
    U.append(crc_units(f, "p_xgb", "XGBoost"))
    U = pd.concat(U, ignore_index=True)
    U.to_csv(HERE / "realism_units.csv", index=False)
    T = table(U)
    T.to_csv(HERE / "realism_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(T.drop(columns=["holm_regions"]).round(3).to_string(index=False))
    print(T[["rule", "holm_regions"]].to_string(index=False))
    # GeoAI value at the same alpha under GeoCRC
    a, b = T.set_index("rule").loc["ERC + GeoCRC"], T.set_index("rule").loc["XGBoost + GeoCRC"]
    print(f"\nW-R2(b): under GeoCRC at alpha {ALPHA}, XGBoost flags {a.small_flagged_per_year - b.small_flagged_per_year:,.0f} fewer "
          f"small fires per year than ERC ({b.small_flagged_per_year:,.0f} vs {a.small_flagged_per_year:,.0f}; share "
          f"{b.small_flagged_share:.3f} vs {a.small_flagged_share:.3f})")


if __name__ == "__main__":
    main()
