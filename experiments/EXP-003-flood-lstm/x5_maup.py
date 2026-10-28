"""R6 X5 (R6 G1): scale and zoning sensitivity of the regional promise (the modifiable areal unit problem).

GeoCRC (alpha = 0.3, as in run.py after R6 X1) is calibrated on HydroBASINS v1c regions of level 2, 3 (main) and 4, and
each calibration is audited at every level. Standard CRC (one calibration, water-year units) is audited at every level.
Each study basin is assigned to the polygon that contains its gauge outlet (Caravan gauge_lat / gauge_lon), North
America ('na') and Arctic ('ar') files. Regions keep the level-3 rule of >= 10 study basins. Basins in a smaller level-4
polygon are merged into one unit per level-3 parent (the rest of that parent); a smaller level-2 polygon is merged with
its level-3 region. The merge rule is applied once, before any loss is seen.

Report (rows = calibration level, columns = audit level): regions above alpha by point estimate and by the one-sided t
test with Holm; shares of deferred and non-informative calibration units (at the calibration level, all scored
region-years); alert days per basin-year (mean over level-3 region-years, as in the main text).

    python x5_maup.py
Outputs (this folder): x5_maup_regions.csv (basin -> region at each level), x5_maup_table.csv.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
from regimecrc import time_forward, above_alpha_test, has_loss

ALPHA, MIN_BASINS = 0.3, 10


def polygon_ids(B, level):
    import geopandas as gpd
    h = pd.concat([gpd.read_file(R.DATA / "hydrobasins" / f"hybas_{r}_lev{level:02d}_v1c.shp") for r in ("na", "ar")])
    pts = gpd.GeoDataFrame(B[["gauge_id"]], geometry=gpd.points_from_xy(B.gauge_lon, B.gauge_lat), crs=4326)
    j = gpd.sjoin(pts, h[["HYBAS_ID", "geometry"]].to_crs(4326), how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return j.HYBAS_ID.reindex(pts.index)


def assign_levels(B):
    """Region label of each basin at levels 2, 3 and 4 (L3 = run.py's region)."""
    out = B[["gauge_id", "region"]].rename(columns={"region": "L3"}).copy()
    for lv in (2, 4):
        ids = polygon_ids(B, lv)
        lab = np.where(ids.notna(), "L%d_" % lv + ids.fillna(0).astype("int64").astype(str), None)
        n = pd.Series(lab).value_counts()
        small = ~pd.Series(lab).isin(n[n >= MIN_BASINS].index).to_numpy()
        lab = np.where(small, "L3rest_" + out.L3.astype(str) if lv == 4 else out.L3.astype(str), lab)
        out[f"L{lv}"] = lab
        print(f"level {lv}: {int(small.sum())} of {len(out)} basins in polygons with < {MIN_BASINS} study basins "
              f"(merged into their level-3 region); {out[f'L{lv}'].nunique()} regions", flush=True)
    return out


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    L = assign_levels(B)
    L.to_csv(HERE / "x5_maup_regions.csv", index=False)
    mult = R.MULTS["miss"]
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], mult)
    T = T.merge(L.drop(columns="L3"), on="gauge_id", how="left").assign(L3=lambda d: d.region)
    levels = ("L2", "L3", "L4")

    kbs, status = {}, {}
    Y, Yc, Yi = R.pool(T, AL, FA, MI, ["wy"], "miss")
    scY = (Y.wy >= R.CALIB_FROM).to_numpy()
    lam, _ = time_forward(Y.wy.to_numpy(), np.full(len(Y), "ALL", object), Yc, R.GRID, ALPHA, calib=scY & has_loss(Yc),
                          score=scY, infeasible="conservative")
    lam_y = dict(zip(Y.wy, lam)); kbs["standard CRC"] = np.array([R.k_of(lam_y.get(w, np.nan))[0] for w in T.wy])
    for c in levels:
        Tc = T.assign(region=T[c])
        Rg, Rc, Ri = R.pool(Tc, AL, FA, MI, ["region", "wy"], "miss")
        sc = (Rg.wy >= R.CALIB_FROM).to_numpy()
        lam, _ = time_forward(Rg.wy.to_numpy(), Rg.region.to_numpy(), Rc, R.GRID, ALPHA, calib=sc & has_loss(Rc), score=sc,
                              infeasible="conservative")
        kbs[f"GeoCRC at {c}"] = R.kb_from(lam, Ri, len(T))
        st = R.audit(Tc, AL, FA, MI, AD, kbs[f"GeoCRC at {c}"], c, "miss")
        status[f"GeoCRC at {c}"] = (len(st), (st.status == "deferred").mean(), (st.status == "non_informative").mean(),
                                    Tc.region.nunique())
    st = R.audit(T, AL, FA, MI, AD, kbs["standard CRC"], "std", "miss")
    status["standard CRC"] = (len(st), (st.status == "deferred").mean(), (st.status == "non_informative").mean(), 1)

    rows = []
    for rule, kb in kbs.items():
        days = R.audit(T.assign(region=T.L3), AL, FA, MI, AD, kb, rule, "miss").days.mean()
        units, dfr, ninf, ncal = status[rule]
        for a in levels:
            u = R.audit(T.assign(region=T[a]), AL, FA, MI, AD, kb, rule, "miss")
            reg = u.groupby("region").loss.mean()
            t = above_alpha_test(u, "region", ALPHA)
            rows.append(dict(rule=rule, calib_regions=ncal, audit_level=a, audit_regions=len(reg),
                             above_point=int((reg > ALPHA).sum()), above_holm=int((t.p_t_holm < 0.05).sum()),
                             worst=float(reg.max()), pooled=float(u.loss.mean()), share_deferred=dfr,
                             share_non_informative=ninf, calib_units=units, alert_days=days))
    X = pd.DataFrame(rows)
    X.to_csv(HERE / "x5_maup_table.csv", index=False)
    pd.set_option("display.width", 220)
    print(X.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
