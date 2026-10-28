"""EXP-001 realism checks (R3, advisor 2026-10-14): E-R1 and E-R2.

E-R1  Regionally refitted intensity model (the operational analogue of region-specific ShakeMap relations): the AW07
      functional form of run.ipe with the magnitude terms (c2, c3, c7) kept at the California values and the intercept
      and distance terms (c1, c4, c5, c6) refitted by least squares on the DYFI boxes (same filters as run.load) of the
      strictly earlier events of the same NSHM 2018 region (by epicentre); pseudo-depth h = 14 km (West), 17 km (CEUS;
      Teng, Baker & Wald 2022). Prequential: one fit before every event. With fewer than 5 earlier events in the region
      the California IPE is used.
E-R2  Regional bias correction: California IPE + mean residual (CDI - IPE) of the earlier events of the same region
      (exactly run.r1_event_units 'bc').
Each predictor (and the California IPE as reference) under three rules: margin 0, one national CRC, GeoCRC (one margin
per NSHM region) at alpha 0.1, one unit per event, scored 2007-2024, all earlier events calibrate, infeasible =
'conservative', deferral below B/alpha - 1 = 9 earlier units. Each calibration unit's residual comes from the fit that
existed before that unit.

Outputs (this folder): realism_units.csv (event x rule), realism_events.csv (adds VI miss, area and people issued >= VI),
realism_table.csv (supplementary table, by rule x region), realism_refit_coefs.csv (prequential coefficients).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R
from regimecrc import step_curve, time_forward, above_alpha_test, between_region_test, effective_target, unit_status

ALPHA, MIN_FIT = 0.10, 5
H = {"West": 14.0, "CEUS": 17.0}
CA = R.AW07["California"]
EARLY_CEUS = ("Bellmont", "Val-des-Monts", "Mineral", "Prague")
D = np.linspace(0, 1500, 7501)


def terms(mag, d_km, h):
    """Fixed (California magnitude) part and the design matrix [1, log R, R, B] of the AW07 form."""
    m = np.asarray(mag, float); R_ = np.sqrt(np.asarray(d_km, float) ** 2 + h ** 2); lr = np.log10(R_)
    fixed = CA["c2"] * (m - 6) + CA["c3"] * (m - 6) ** 2 + CA["c7"] * m * lr
    return fixed, np.column_stack([np.ones_like(lr), lr, R_, np.maximum(0.0, np.log10(R_ / 30.0))])


def ipe_coef(mag, d_km, c):
    if c is None:
        return R.ipe(mag, d_km, "California")
    fixed, X = terms(mag, d_km, c["h"])
    return fixed + X @ np.array([c["c1"], c["c4"], c["c5"], c["c6"]])


def prequential_refit(b, ev):
    """Coefficients used for each event (None = California IPE, fewer than MIN_FIT earlier events in its region)."""
    t = ev.time.astype("int64").to_numpy(); reg = ev.region.to_numpy()
    tb = b.time.astype("int64").to_numpy(); rb = b.region.to_numpy()
    coefs, rows = [], []
    for i in range(len(ev)):
        past = (t < t[i]) & (reg == reg[i])
        if past.sum() < MIN_FIT:
            coefs.append(None); rows.append(dict(event=ev.event[i], region=reg[i], n_fit_events=int(past.sum()), california=True))
            continue
        m = (tb < t[i]) & (rb == reg[i])
        h = H[reg[i]]
        fixed, X = terms(b.mag[m], b.dist_km[m], h)
        beta = np.linalg.lstsq(X, b.cdi[m].to_numpy() - fixed, rcond=None)[0]
        c = dict(c1=beta[0], c4=beta[1], c5=beta[2], c6=beta[3], h=h)
        coefs.append(c); rows.append(dict(event=ev.event[i], region=reg[i], n_fit_events=int(past.sum()), california=False,
                                          n_fit_boxes=int(m.sum()), **c))
    return coefs, pd.DataFrame(rows)


def main():
    b = R.load()
    U0, b, pred = R.r1_event_units(b, (ALPHA,))                 # adds b.region (epicentre) and the 'bc' predictor
    ev = b.groupby("event").agg(time=("time", "first"), region=("region", "first"), mag=("mag", "first"),
                                place=("place", "first"), ev_lon=("ev_lon", "first"), ev_lat=("ev_lat", "first")
                                ).sort_values("time").reset_index()
    t = ev.time.astype("int64").to_numpy(); reg = ev.region.to_numpy()
    score = (ev.time >= R.SCORE_FROM).to_numpy()
    coefs, C = prequential_refit(b, ev)
    C.to_csv(HERE / "realism_refit_coefs.csv", index=False)
    cmap = dict(zip(ev.event, coefs))
    refit = pd.Series(np.nan, index=b.index)
    for e, g in b.groupby("event"):
        refit[g.index] = ipe_coef(g.mag, g.dist_km, cmap[e])
    bias = (pred["bc"] - b.mmi_ipe).groupby(b.event).first()
    P = {"California IPE (transferred as is)": b.mmi_ipe, "Regional bias correction (E-R2)": pred["bc"],
         "Regionally refitted IPE (E-R1)": refit}
    curve_of = {"California IPE (transferred as is)": lambda e, m: R.ipe(m, D, "California"),
                "Regional bias correction (E-R2)": lambda e, m: R.ipe(m, D, "California") + bias[e],
                "Regionally refitted IPE (E-R1)": lambda e, m: ipe_coef(np.full_like(D, m), D, cmap[e])}
    n_past = {"national": np.array([int((t < t[i]).sum()) for i in range(len(ev))]),
              "GeoCRC": np.array([int(((t < t[i]) & (reg == reg[i])).sum()) for i in range(len(ev))])}
    out = []
    for pk, p in P.items():
        curves = np.array([step_curve((b.cdi - p)[b.event == e].to_numpy(), R.GRID) for e in ev.event])
        u = ev.assign(lam=0.0, loss=curves[:, 0], rule="margin 0", status="certified", n_past=np.nan)
        out.append(u[score].assign(predictor=pk))
        for rule, regime in (("one national CRC", np.full(len(ev), "CONUS", object)), ("GeoCRC", reg)):
            lam, loss = time_forward(t, regime, curves, R.GRID, ALPHA, score=score, infeasible="conservative")
            k = "national" if rule != "GeoCRC" else "GeoCRC"
            u = ev.assign(lam=lam, loss=loss, rule=rule, status=unit_status(lam, R.GRID[-1]), n_past=n_past[k],
                          eff_target=effective_target(ALPHA, n_past[k]))
            out.append(u[score].assign(predictor=pk))
    U = pd.concat(out, ignore_index=True)
    U["year"] = U.time.dt.year
    # decisions: VI places issued below VI, radius / area / people issued >= VI (circle around the epicentre)
    miss, rad = [], []
    for _, u in U.iterrows():
        g = b[b.event == u.event]
        if not np.isfinite(u.lam):
            miss.append(np.nan); rad.append(np.nan); continue
        issued = P[u.predictor].loc[g.index] + u.lam
        hi = (g.cdi >= 6).to_numpy()
        miss.append(float((issued[hi] < 6).mean()) if hi.any() else np.nan)
        v = curve_of[u.predictor](u.event, u.mag) + u.lam
        rad.append(float(D[v >= 6].max()) if (v >= 6).any() else 0.0)
    U["miss_vi"], U["radius_vi_km"] = miss, rad
    U["n_vi"] = U.event.map(b[b.cdi >= 6].groupby("event").size()).fillna(0).astype(int)
    U["area_vi_km2"] = np.pi * U.radius_vi_km ** 2
    prof = {e: R.pop_profile(g.ev_lon.iloc[0], g.ev_lat.iloc[0], g.radius_vi_km.max())
            for e, g in U[U.radius_vi_km > 0].groupby("event")}
    U["pop_vi"] = [np.nan if not np.isfinite(r) else 0.0 if r <= 0 else float(prof[e][1][np.searchsorted(prof[e][0], r, side="right")])
                   for e, r in zip(U.event, U.radius_vi_km)]
    U["california_fallback"] = U.event.map(C.set_index("event").california)
    U.to_csv(HERE / "realism_events.csv", index=False)
    U.drop(columns=["miss_vi", "radius_vi_km", "area_vi_km2", "pop_vi"]).to_csv(HERE / "realism_units.csv", index=False)

    rows = []
    for (pk, rule), d in U.groupby(["predictor", "rule"], sort=False):
        name = f"{pk}, {rule}"
        tt = above_alpha_test(d, "region", ALPHA).set_index("region")
        bt = between_region_test(d, "region", "year", n_perm=4999)
        for rg in ("West", "CEUS"):
            x = d[d.region == rg]; c = x[x.lam.notna()]
            vi = c.miss_vi.notna()
            rows.append(dict(predictor=pk, rule=rule, region=rg, events=len(x), deferred=int(x.lam.isna().sum()),
                             non_informative=int((x.status == "non_informative").sum()), risk=c.loss.mean(),
                             pooled_risk=d.loss.mean(), above_alpha=bool(c.loss.mean() > ALPHA),
                             p_t_holm=tt.p_t_holm.get(rg, np.nan), sd_between=bt["sd_between"], p_perm=bt["p_perm"],
                             margin_mean=c.lam.mean(),
                             miss_vi_boxes=(c.miss_vi[vi] * c.n_vi[vi]).sum() / c.n_vi[vi].sum() if vi.any() else np.nan,
                             miss_vi_event_mean=c.miss_vi.mean(), area_vi_km2_mean=c.area_vi_km2.mean(), pop_vi_mean=c.pop_vi.mean(),
                             area_vi_km2_median=c.area_vi_km2.median(), pop_vi_median=c.pop_vi.median(),
                             early_ceus_deferred=", ".join(p.split(",")[0] for p in x.place[x.lam.isna()] if any(k in p for k in EARLY_CEUS))
                             if rg == "CEUS" else ""))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / "realism_table.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(f"{len(ev)} events, scored {score.sum()}; refit prequential: California fallback for "
          f"{int(C.california[C.region == 'CEUS'].sum())} of {int((C.region == 'CEUS').sum())} CEUS events "
          f"({int(C[C.region == 'CEUS'].california[score[ev.region == 'CEUS']].sum())} of {int(score[ev.region == 'CEUS'].sum())} scored) "
          f"and {int(C.california[C.region == 'West'].sum())} West events")
    print(C[~C.california].groupby("region").tail(1).round(4).to_string(index=False))
    print(T.drop(columns=["early_ceus_deferred"]).round(3).to_string(index=False))
    print(T[T.region == "CEUS"][["predictor", "rule", "early_ceus_deferred"]].to_string(index=False))
    # common CEUS events certified by every GeoCRC row, so the predictor comparison is on identical events
    cert = set.intersection(*[set(d.event[d.lam.notna()]) for _, d in U[(U.rule == "GeoCRC") & (U.region == "CEUS")].groupby("predictor")])
    g = U[U.event.isin(cert)].groupby(["predictor", "rule"], sort=False)
    s = g[["loss", "miss_vi", "area_vi_km2", "pop_vi"]].mean().join(g[["area_vi_km2", "pop_vi"]].median(), rsuffix="_median")
    print(f"\nCEUS events certified by GeoCRC under every predictor: {len(cert)}"); print(s.round(3).to_string())


if __name__ == "__main__":
    main()
