"""Small extracts for the wildfire figures (R2 model, alpha 0.25), so the figure scripts need no model refit.

fig_extract_curves.csv   loss curves of every GACC-year 2002-2024 and of every national year: unit (GACC or CONUS), year,
                         pstar (cut-off = 1 - lambda), loss (share of large fires with p < pstar); cut-offs from 1e-4 to 1.
fig_extract_example.csv  one real large fire of 2015-2024 flagged under its GACC's cut-off but not under the national one
                         (and not under the default 0.5), preferring a GACC where the national cut-off fails (Holm), a
                         named fire, a large final size and a probability clearly between the two cut-offs.
fig_extract_fires.csv    every fire of the example's GACC-year (p, large) for the probability panel.

Thresholds are read from ../units.csv (RegimeCRC (GACC), Global CRC); nothing is recalibrated.

    python fire_extract.py
"""
from __future__ import annotations
import sqlite3, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parents[1] / "src"))
import run as R

ALPHA = 0.25


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet")
    f["p"] = R.fit_predict(f)
    f["CONUS"] = "CONUS"
    keep = (1 - R.GRID) >= 1e-4
    rows = []
    for by in ("gacc", "CONUS"):
        su, SC, _ = R.unit_curves(f[f.FIRE_YEAR >= R.CALIB_FROM], [by, "FIRE_YEAR"])
        for i, r in su.iterrows():
            rows.append(pd.DataFrame({"unit": r[by], "year": int(r.FIRE_YEAR), "pstar": 1 - R.GRID[keep], "loss": SC[i][keep]}))
    cv = pd.concat(rows, ignore_index=True)
    cv.to_csv(HERE / "fig_extract_curves.csv", index=False, float_format="%.6g")
    print(f"curves: {cv.unit.nunique()} units, {cv.year.nunique()} years, {len(cv):,} rows")

    U = pd.read_csv(EXP / "units.csv"); U = U[np.isclose(U.alpha, ALPHA)]
    g_cut = U[U.scheme == "RegimeCRC (GACC)"].set_index(["gacc", "FIRE_YEAR"]).lam.rsub(1).rename("p_geo")
    n_cut = U[U.scheme == "Global CRC"].groupby("FIRE_YEAR").lam.first().rsub(1).rename("p_nat")
    S = pd.read_csv(EXP / "alpha_sweep.csv"); S = S[np.isclose(S.alpha, ALPHA) & (S.scheme == "Global CRC")]
    failing = set(S[S.p_t_holm < 0.05].audit)
    d = f[(f.FIRE_YEAR >= R.SCORE_FROM) & f[R.TARGET] & f.erc.notna()].join(g_cut, on=["gacc", "FIRE_YEAR"])
    d = d.join(n_cut, on="FIRE_YEAR")
    c = d[(d.p >= d.p_geo) & (d.p < d.p_nat)].copy()
    lr = np.minimum(np.log10(c.p / c.p_geo), np.log10(c.p_nat / c.p))           # distance to the nearer cut-off
    c["score"] = 2.0 * c.gacc.isin(failing) + np.log10(c.FIRE_SIZE) + 4 * lr.clip(upper=0.3)
    db = R.DATA / "fpa_fod_7th" / "sqlite" / "Data" / "FPA_FOD_20260615.sqlite"
    top = c.sort_values("score", ascending=False).head(40)
    ids = ",".join(str(int(x)) for x in top.FOD_ID)
    names = pd.read_sql(f"select FOD_ID, FIRE_NAME from Fires where FOD_ID in ({ids})", sqlite3.connect(db)).set_index("FOD_ID").FIRE_NAME
    top["name"] = top.FOD_ID.astype(int).map(names)
    ok = top.name.notna() & ~top.name.astype(str).str.strip().str.upper().isin(["", "NONE", "UNKNOWN", "N/A"]) \
        & ~top.name.astype(str).str.strip().str.isdigit()
    ex = top[ok].iloc[0]
    out = pd.DataFrame([dict(fod_id=int(ex.FOD_ID), name=str(ex["name"]).strip().title(), gacc=ex.gacc, year=int(ex.FIRE_YEAR),
                             date=pd.Timestamp(ex.date).strftime("%d %b %Y"), lon=ex.LONGITUDE, lat=ex.LATITUDE, p=ex.p,
                             p_geo=ex.p_geo, p_nat=ex.p_nat, p_default=0.5, size_ac=ex.FIRE_SIZE, erc=ex.erc, vs=ex.vs,
                             n_past=int(U[(U.scheme == "RegimeCRC (GACC)") & (U.gacc == ex.gacc) & (U.FIRE_YEAR == ex.FIRE_YEAR)].n_calib.iloc[0]))])
    assert out.p.iloc[0] >= out.p_geo.iloc[0] and out.p.iloc[0] < out.p_nat.iloc[0] < 0.5
    out.to_csv(HERE / "fig_extract_example.csv", index=False)
    yr = f[(f.gacc == ex.gacc) & (f.FIRE_YEAR == ex.FIRE_YEAR)][["p", R.TARGET]].rename(columns={R.TARGET: "large"})
    yr.to_csv(HERE / "fig_extract_fires.csv", index=False, float_format="%.6g")
    print(f"{len(c):,} candidate fires; national failing GACCs {sorted(failing)}")
    print(out.T.to_string())


if __name__ == "__main__":
    main()
