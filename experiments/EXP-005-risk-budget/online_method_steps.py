"""Data for the step-by-step introduction of GeoCRC on the online supplement (flood case, alpha = 0.3).

The four steps follow the flood animation made for talks: (1) past years' loss curves plus one imagined year with every
flood missed give the calibration risk, and standard CRC takes the least cautious lambda within alpha for water year
2013; (2) that single lambda, applied year by year in 2007-2018, keeps the pooled loss within alpha but not every
region; (3) GeoCRC repeats the calibration inside each region with its own past years; (4) the regional losses and costs
of both rules. Nothing is recomputed beyond the loss curves themselves: a flood is warned at lambda exactly when its
forecast ratio r >= lambda (EXP-003 fig_extract_floods.csv), and both lambdas are checked against EXP-003 units.csv.

    python online_method_steps.py        # prints the summary; build_online_supplement.py imports method_steps()
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
FLOOD = HERE.parent / "EXP-003-flood-lstm"
ALPHA, YEAR = 0.3, 2013
PAST = list(range(1998, YEAR))


def method_steps() -> dict:
    from supp_tables import FLOOD as NAMES
    F = pd.read_csv(FLOOD / "fig_extract_floods.csv", dtype={"region": str})
    F = F[F.region.isin(NAMES)].assign(r=lambda d: d.r.replace(-np.inf, 0.0))
    grid = np.sort(pd.read_csv(FLOOD / "fig_extract_curves.csv", usecols=["m"]).m.unique())   # 0 = alert every day

    def curve(r):
        r = np.asarray(r)
        return np.array([np.mean(r < m) for m in grid])

    def calib(curves):
        L = np.array(curves)
        R = (L.sum(0) + 1) / (len(L) + 1)                                   # one imagined year with every flood missed
        return R, grid[np.nonzero(R <= ALPHA + 1e-12)[0].max()]

    r3 = lambda a: [round(float(v), 3) for v in a]
    nat = {y: curve(F[F.wy == y].r) for y in PAST if (F.wy == y).any()}
    R_nat, lam_std = calib(list(nat.values()))
    U = pd.read_csv(FLOOD / "units.csv", dtype={"region": str})
    U = U[np.isclose(U.alpha, ALPHA)]
    u13 = U[U.wy == YEAR]
    assert abs(lam_std - float(u13[u13.scheme == "Global CRC"].m.iloc[0])) < 1e-9
    chk = u13[u13.scheme == "RegimeCRC (HydroBASINS)"].set_index("region").m
    rep = pd.read_csv(FLOOD / "x1_region_report.csv", index_col=0)
    regions = {}
    for g, name in NAMES.items():
        d = F[(F.region == g) & (F.wy < YEAR)]
        cur = {y: curve(d[d.wy == y].r) for y in PAST if (d.wy == y).any()}
        R, lam = calib(list(cur.values()))
        assert abs(lam - chk[g]) < 1e-9, f"regional lambda differs from units.csv for {name}"
        x = rep.loc[name]
        regions[g] = dict(name=name, n_past=len(cur), curves={int(y): r3(c) for y, c in cur.items()}, R=r3(R),
                          lam=round(float(lam), 3), loss_std=float(x.std_loss), loss_geo=float(x.geo_loss),
                          days_std=float(x.std_days), days_geo=float(x.geo_days),
                          fail_std=bool(x.std_holm), fail_geo=bool(x.geo_holm))
    sc = U[U.scheme.isin(["Global CRC", "RegimeCRC (HydroBASINS)"]) & (U.wy >= 2007)]
    loss, days = sc.groupby("scheme").loss.mean(), sc.groupby("scheme").days.mean()
    return dict(alpha=ALPHA, year=YEAR, past=[int(y) for y in nat], grid=r3(grid),
                national=dict(curves={int(y): r3(c) for y, c in nat.items()}, R=r3(R_nat), lam=round(float(lam_std), 3)),
                regions=regions,
                summary=dict(loss_std=round(float(loss["Global CRC"]), 3), loss_geo=round(float(loss["RegimeCRC (HydroBASINS)"]), 3),
                             days_std=round(float(days["Global CRC"]), 1), days_geo=round(float(days["RegimeCRC (HydroBASINS)"]), 1),
                             fail_std=int(rep.std_holm.sum()), fail_geo=int(rep.geo_holm.sum()),
                             above_geo=int((rep.geo_loss > ALPHA).sum())))


def stage(M: dict, data_root: Path, crs: str, simplify_m: float = 9000) -> dict:
    """Map layer of the animated steps 2-4: region outlines, land and gauges in a unit frame (x 0-1000, y down), each gauge
    with the share of its floods not warned in 2007-2018 under standard CRC and under GeoCRC (year-by-year settings of
    EXP-003 units.csv). The GeoCRC shares are checked against EXP-003 x8_basin_miss.csv."""
    import geopandas as gpd
    from supp_tables import FLOOD as NAMES
    hyb = pd.concat([gpd.read_file(data_root / "caravan" / "hydrobasins" / f"hybas_{x}_lev03_v1c.shp") for x in ("na", "ar")])
    hyb["HYBAS_ID"] = hyb.HYBAS_ID.astype(str)
    hyb = gpd.GeoDataFrame(hyb, crs="EPSG:4326").to_crs(crs)
    hyb["geometry"] = hyb.geometry.simplify(simplify_m)
    study = hyb[hyb.HYBAS_ID.isin(NAMES)]
    x0, y0, x1, y1 = study.total_bounds
    pad = 0.03 * (x1 - x0)
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    k = 1000 / (x1 - x0)
    land = hyb[~hyb.HYBAS_ID.isin(NAMES)].clip((x0, y0, x1, y1)).union_all().simplify(3 * simplify_m)
    land = type(land)([q for q in getattr(land, "geoms", [land]) if q.area > 4e9])          # drop islands below 4,000 km2

    def path(geom):
        polys = geom.geoms if hasattr(geom, "geoms") else [geom]
        out = []
        for p in polys:
            for ring in [p.exterior, *p.interiors]:
                xy = [(round((x - x0) * k), round((y1 - y) * k)) for x, y in ring.coords]
                xy = [q for i, q in enumerate(xy) if i == 0 or q != xy[i - 1]]                 # integer units: drop repeats
                if len(xy) > 3:
                    out.append("M" + "L".join(f"{a},{b}" for a, b in xy) + "Z")
        return "".join(out)

    B = pd.read_csv(data_root / "caravan" / "basins.csv", dtype={"region": str}, usecols=["gauge_id", "gauge_lat", "gauge_lon", "region"])
    B = B[B.region.isin(NAMES)]
    gx, gy = gpd.GeoSeries(gpd.points_from_xy(B.gauge_lon, B.gauge_lat), crs=4326).to_crs(crs).pipe(lambda s: (s.x.to_numpy(), s.y.to_numpy()))
    F = pd.read_csv(FLOOD / "fig_extract_floods.csv", dtype={"region": str})
    F = F[F.region.isin(NAMES) & F.wy.between(2007, 2018)].assign(r=lambda d: d.r.replace(-np.inf, 0.0))
    U = pd.read_csv(FLOOD / "units.csv", dtype={"region": str})
    U = U[np.isclose(U.alpha, M["alpha"]) & U.wy.between(2007, 2018)]
    for s, col in (("Global CRC", "std"), ("RegimeCRC (HydroBASINS)", "geo")):
        lam = U[U.scheme == s].set_index(["region", "wy"]).m
        F[col] = F.r.to_numpy() < lam.reindex(pd.MultiIndex.from_arrays([F.region, F.wy])).to_numpy()   # True = not warned
    per = F.groupby("gauge_id").agg(n=("r", "size"), std=("std", "mean"), geo=("geo", "mean"))
    X8 = pd.read_csv(FLOOD / "x8_basin_miss.csv").set_index("gauge_id")
    assert np.allclose(per.geo.reindex(X8.index), X8.miss) and (per.n.reindex(X8.index) == X8.floods).all()
    order = {g: i for i, g in enumerate(sorted(NAMES, key=lambda g: study.set_index("HYBAS_ID").geometry[g].representative_point().x))}
    per = per.reindex(B.gauge_id)
    gauges = [[round((x - x0) * k, 1), round((y1 - y) * k, 1), order[g], None if np.isnan(a) else round(float(a), 3),
               None if np.isnan(b) else round(float(b), 3)] for x, y, g, a, b in zip(gx, gy, B.region, per["std"], per["geo"])]
    regions = [dict(id=g, name=NAMES[g], no=order[g] + 1, d=path(geom), lx=round((geom.representative_point().x - x0) * k),
                    ly=round((y1 - geom.representative_point().y) * k)) for g, geom in zip(study.HYBAS_ID, study.geometry)]
    return dict(w=1000, h=round((y1 - y0) * k, 1), land=path(land), regions=sorted(regions, key=lambda r: r["no"]), gauges=gauges)


if __name__ == "__main__":
    import json
    D = method_steps()
    print(f"grid {len(D['grid'])} settings; past years {D['past'][0]}-{D['past'][-1]}; standard lambda {D['national']['lam']}")
    print("summary", D["summary"])
    for g in D["regions"].values():
        print(f"  {g['name']:24s} n={g['n_past']:2d} lam={g['lam']:.3f} loss std {g['loss_std']:.3f} geo {g['loss_geo']:.3f}")
    print(f"{len(json.dumps(D)) / 1e3:.0f} kB as JSON")
