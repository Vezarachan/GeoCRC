"""EXP-001: RegimeCRC for decision-time shaking estimates (CONUS earthquakes, IPE vs DYFI).

Decision: minutes after an earthquake, before any felt reports arrive, the IPE (Atkinson & Wald 2007, California
coefficients, epicentral distance) gives a predicted intensity for every place. The agency acts on a certified
intensity IPE + lambda (e.g. inspect places certified at MMI >= VI). Loss of a unit = share of DYFI boxes (>= 3
responses) whose observed CDI exceeds IPE + lambda. alpha = 0.1.

Units are event-regime pairs (an event contributes one unit per regime in which it has >= MIN_BOXES boxes); regimes
partition the territory by box location. Time-forward: a unit is calibrated only with strictly earlier events of
the same regime. Schemes: national (one regime); expert West/CEUS = the USGS NSHM 1996-2018 WUS/CEUS ground-motion boundary
(nshmp-haz wus-ceus-boundary.geojson; equals the ShakeMap/STREC active/stable boundary in CONUS; see BOUNDARY.md), with
sensitivity runs for 104 W, the 2023 NSHM boundary and epicentre-based assignment; GeoRegime
spatial-regime regression learned on events before 2016 (the structure fold) and calibrated only on 2016+ events, so
regimes never see the calibration losses (places more than one cell from the learned map defer) (as if no expert partition existed;
ablation). Rule: an expert partition is used as is when it exists; GeoRegime only otherwise. The number of
regimes is chosen on the structure fold by 5-fold event-blocked cross-validation of the regime error models with
the smallest CV error (`select_n_regimes`, argmin; the earlier one-standard-error wording was stale, R1). The soft-membership variant (RobustGeoCP strategy, 50 bootstrap refits)
was run on 2026-10-07 and is recorded in CARD.md; it is kept in src but not in this main run.

Outputs (this folder): units.csv, summary.csv, printed tables.
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from regimecrc import (OUTSIDE, step_curve, time_forward, georegime_partition, assign_nearest, grid_cells, summarise,
                       min_units, select_n_regimes, effective_target, above_alpha_test, paired_test, unit_status)

HERE = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed" / "eq_dyfi_boxes_conus_m4.5.parquet"   # D001b (all M >= 4.5 with DYFI; fetch.py)
MAINSHOCKS_ONLY = True                              # Gardner-Knopoff mainshocks: one independent unit per sequence
ALPHA, MIN_RESP, MIN_BOXES_EVENT, MIN_BOXES_UNIT = 0.10, 3, 30, 10
GRID = np.linspace(0, 4, 401)
SCORE_FROM = pd.Timestamp("2007-01-01", tz="UTC")   # AW07 was published in 2007: later events are out of its fitting data
LEARN_UNTIL = pd.Timestamp("2016-01-01", tz="UTC")  # data-driven regimes are learned on earlier events only
CELL_M = 100_000.0
AUX = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "eq_dyfi" / "aux"
POP = AUX / "ghs_pop" / "GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.tif"   # GHS-POP R2023A, epoch 2020, 1 km Mollweide (JRC)
MAP_DIST = 1.5                                      # a learned cell or one of its 8 neighbours (cell units)
P_MAX = 6                                           # largest number of (sub-)regimes considered; p chosen by 5-fold event CV (argmin)
EXCLUDE = {"ci10320621"}    # R1 EQ7: duplicate of nn00385392 (2008 Mogul/Reno earthquake, mislocated by about 110 km)
ALPHAS_R1 = (0.10,)         # main alpha for the earthquake case (C6 open for this case); the sweep covers 0.05-0.5
# Atkinson & Wald (2007) IPE coefficients, MMI = c1 + c2 (M-6) + c3 (M-6)^2 + c4 log R + c5 R + c6 B + c7 M log R,
# R = sqrt(D^2 + h^2), B = max(0, log10(R / 30)) as in fetch.ipe_aw07. California values as used since D001.
# CEUS values: NOT VERIFIED against AW07 Table 1 (recalled; h = 17 km confirmed by Teng, Baker & Wald 2022). The paper is
# not accessible (TUM has no SRL subscription, 2026-10-11), so the 'AW07 regional' control is off by default (AW07_CONTROL).
AW07 = {"California": dict(c1=12.27, c2=2.270, c3=0.1304, c4=-1.30, c5=-0.0007070, c6=1.95, c7=-0.577, h=14.0),
        "CEUS": dict(c1=11.72, c2=2.36, c3=0.1155, c4=-0.44, c5=-0.002044, c6=2.31, c7=-0.479, h=17.0)}


AW07_CONTROL = False        # R1 EQ1: AW07 CEUS-coefficient control; on only once the coefficients are verified


def ipe(mag, d_km, which="California"):
    c = AW07[which]
    R = np.sqrt(np.asarray(d_km, float) ** 2 + c["h"] ** 2)
    B = np.maximum(0.0, np.log10(R / 30.0))
    m = np.asarray(mag, float)
    return (c["c1"] + c["c2"] * (m - 6) + c["c3"] * (m - 6) ** 2 + c["c4"] * np.log10(R) + c["c5"] * R + c["c6"] * B
            + c["c7"] * m * np.log10(R))


def wus_polygon(version="2018"):
    """Western-US ground-motion domain as a lon/lat polygon (USGS NSHM; files and provenance in BOUNDARY.md)."""
    import shapely
    from shapely.geometry import Polygon, shape
    if version == "2018":      # NSHM 1996-2018 WUS/CEUS line (north to south), closed through the western side of the map
        c = json.load(open(AUX / "nshm2014-2018_wus-ceus-boundary.geojson"))["geometry"]["coordinates"]
        poly = Polygon(c + [(-101.0, 22.95), (-127.05, 22.95), (-127.05, 53.05), (-116.0, 53.05)])
    else:                      # 2023 NSHM: active (WUS) grid-system polygon
        poly = shape(json.load(open(AUX / "nshm2023_grid-system-active.geojson"))["geometry"])
    shapely.prepare(poly)
    return poly


def west_ceus(lon, lat, version="2018"):
    import shapely
    if version == "104W":
        return np.where(np.asarray(lon) < -104, "West", "CEUS")
    return np.where(shapely.contains_xy(wus_polygon(version), np.asarray(lon, float), np.asarray(lat, float)), "West", "CEUS")


def load():
    b = pd.read_parquet(DATA)
    b = b[(b.nresp >= MIN_RESP) & b.box_us].copy()           # boxes on US land only
    if MAINSHOCKS_ONLY:
        b = b[b.mainshock]
    b = b[~b.event.isin(EXCLUDE)]
    b["time"] = pd.to_datetime(b["time"], utc=True)
    b["r"] = b.cdi - b.mmi_ipe                          # required margin of a box
    nb = b.groupby("event").size(); b = b[b.event.isin(nb.index[nb >= MIN_BOXES_EVENT])].reset_index(drop=True)
    return b


def units_for(b, regime_col):
    rows, curves = [], []
    for (e, g), d in b.groupby(["event", regime_col]):
        if len(d) < MIN_BOXES_UNIT:
            continue
        rows.append({"event": e, "regime": g, "time": d.time.iloc[0], "n_boxes": len(d), "audit": d.reg_expert.mode().iloc[0]})
        curves.append(step_curve(d.r.to_numpy(), GRID))
    return pd.DataFrame(rows), np.array(curves)


def run_scheme(b, regime_col, name, score_mask_fn, calib_mask_fn=None):
    u, C = units_for(b, regime_col)
    t = u.time.astype("int64").to_numpy()
    calib = None if calib_mask_fn is None else calib_mask_fn(u).to_numpy()
    lam, loss = time_forward(t, u.regime.to_numpy(), C, GRID, ALPHA, calib=calib, score=score_mask_fn(u).to_numpy())
    u["lam"], u["loss"], u["scheme"] = lam, loss, name
    return u[score_mask_fn(u)]


def r1_event_units(b, alphas, calib_from=None):
    """R1 primary design (EQ6, EQ4): every event is one unit, assigned to the NSHM 2018 region of its epicentre, so all
    schemes are scored on identical units (2007-2024; all earlier events from 2000 calibrate). Schemes (C1, EQ1, C8):
      Global CRC                              one national margin on the California IPE
      RegimeCRC (NSHM)                        one margin per region (West / CEUS)
      Regional plug-in (NSHM)                 smallest margin with mean past regional loss <= alpha
      AW07 regional + Global CRC              AW07 with CEUS coefficients for CEUS epicentres, one margin (only with
                                              AW07_CONTROL; coefficients unverified)
      Regional bias correction + Global CRC   IPE + mean residual (CDI - IPE) of earlier events of the same region,
                                              one national margin
      Raw IPE (current practice)              margin 0
    CRC uses infeasible='conservative' (no feasible margin = the largest margin, non-informative).
    calib_from (R6 X2 sensitivity): only events from this time on calibrate the margins (default: all earlier events)."""
    b = b.copy()
    b["region"] = west_ceus(b.ev_lon, b.ev_lat, "2018")
    b["ipe_reg"] = np.where(b.region == "CEUS", ipe(b.mag, b.dist_km, "CEUS"), b.mmi_ipe)
    ev = b.groupby("event").agg(time=("time", "first"), region=("region", "first"), mag=("mag", "first"),
                                place=("place", "first"), n_boxes=("cdi", "size"), r_mean=("r", "mean"),
                                ev_lon=("ev_lon", "first"), ev_lat=("ev_lat", "first")).sort_values("time").reset_index()
    t = ev.time.astype("int64").to_numpy(); reg = ev.region.to_numpy()
    # time-forward regional mean residual of earlier events (0 before the first earlier event of the region)
    ev["bias"] = [ev.r_mean[(t < t[i]) & (reg == reg[i])].mean() if ((t < t[i]) & (reg == reg[i])).any() else 0.0 for i in range(len(ev))]
    pred = {"ca": b.mmi_ipe, "reg": b.ipe_reg, "bc": b.mmi_ipe + b.event.map(ev.set_index("event").bias)}
    curves = {k: np.array([step_curve((b.cdi - v)[b.event == e].to_numpy(), GRID) for e in ev.event]) for k, v in pred.items()}
    score = (ev.time >= SCORE_FROM).to_numpy()
    allR = np.full(len(ev), "CONUS", object)
    calib = np.ones(len(ev), bool) if calib_from is None else (ev.time >= calib_from).to_numpy()
    n_past = {"CONUS": np.array([int((calib & (t < t[i])).sum()) for i in range(len(ev))]),
              "region": np.array([int((calib & (t < t[i]) & (reg == reg[i])).sum()) for i in range(len(ev))])}
    schemes = (("Global CRC", allR, "ca", "crc", "CONUS"), ("RegimeCRC (NSHM)", reg, "ca", "crc", "region"),
               ("Regional plug-in (NSHM)", reg, "ca", "plugin", "region"),
               ("Regional bias correction + Global CRC", allR, "bc", "crc", "CONUS"))
    if AW07_CONTROL:
        schemes += (("AW07 regional + Global CRC", allR, "reg", "crc", "CONUS"),)
    out = []
    for a in alphas:
        for name, regime, pk, rule, npk in schemes:
            lam, loss = time_forward(t, regime, curves[pk], GRID, a, calib=calib, score=score, rule=rule, infeasible="conservative")
            u = ev.assign(lam=lam, loss=loss, scheme=name, alpha=a, predictor=pk, audit=ev.region, n_past=n_past[npk],
                          eff_target=effective_target(a, n_past[npk]), status=unit_status(lam, GRID[-1]))
            out.append(u[score])
    raw = ev.assign(lam=0.0, loss=curves["ca"][:, 0], scheme="Raw IPE (current practice)", alpha=np.nan, predictor="ca",
                    audit=ev.region, n_past=np.nan, eff_target=np.nan, status="certified")
    out.append(raw[score])
    return pd.concat(out, ignore_index=True), b, pred


def pop_profile(lon, lat, rmax_km):
    """Population (GHS-POP 2020, 1 km Mollweide) by great-circle distance from (lon, lat) up to rmax_km: returns the
    sorted distances of the populated cells and the cumulative population, so pop(r) = cum[searchsorted(dist, r)]."""
    import rasterio
    from rasterio.windows import from_bounds
    from pyproj import Transformer
    with rasterio.open(POP) as src:
        x0, y0 = Transformer.from_crs(4326, src.crs, always_xy=True).transform(lon, lat)
        h = 1.6 * rmax_km * 1000 + 2000                # Mollweide scale distortion in CONUS is well below 1.6
        w = from_bounds(x0 - h, y0 - h, x0 + h, y0 + h, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=w, boundless=True, fill_value=0.0)
        tr = src.window_transform(w)
        crs = src.crs
    a[~np.isfinite(a) | (a < 0)] = 0.0
    r, c = np.nonzero(a > 0)
    xs, ys = rasterio.transform.xy(tr, r, c)
    lo, la = Transformer.from_crs(crs, 4326, always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    p1, p2, dl = np.radians(lat), np.radians(la), np.radians(lo - lon)
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
    o = np.argsort(d)
    return d[o], np.r_[0.0, np.cumsum(a[r, c][o])]


def decision_and_area(U, b, pred, out="eq3_certified_events.csv"):
    """EQ2: per scheme and region, the share of boxes with CDI >= VI (>= V) whose certified intensity (predictor + margin)
    is below VI (V), pooled over boxes of acting events; number of events with such boxes. EQ3: certified area (km2) and
    population (GHS-POP 2020, all land within the circle) at MMI >= VI and >= V per event, from the scheme's predictor
    (+ margin) against epicentral distance (circle around the epicentre; radii capped at 1,500 km). Per-event radii go to
    `out` (R2-EQ2: the sweep writes its own file, so it no longer overwrites the main one)."""
    d = np.linspace(0, 1500, 7501)
    rows, radii = [], []
    for (sch, a), u in U.groupby(["scheme", "alpha"], dropna=False, sort=False):
        u = u[u.lam.notna()]
        lam = u.set_index("event").lam
        bb = b[b.event.isin(lam.index)]
        cert = pred[u.predictor.iloc[0]].loc[bb.index] + bb.event.map(lam)
        for reg_ in ("West", "CEUS"):
            m = (bb.region == reg_).to_numpy()
            row = dict(scheme=sch, alpha=a, region=reg_, events=int((u.region == reg_).sum()))
            for lv in (6, 5):
                hi = m & (bb.cdi >= lv).to_numpy()
                row[f"miss_cdi{lv}"] = float((cert[hi] < lv).mean()) if hi.any() else np.nan
                row[f"events_cdi{lv}"] = int(bb.event[hi].nunique())
            for _, e in u[u.region == reg_].iterrows():
                if u.predictor.iloc[0] == "reg" and reg_ == "CEUS":
                    v = ipe(np.full_like(d, e.mag), d, "CEUS")
                else:
                    v = ipe(np.full_like(d, e.mag), d, "California")
                v = v + e.lam + (e.bias if u.predictor.iloc[0] == "bc" else 0.0)
                for lv in (6, 5):
                    ok = v >= lv
                    radii.append(dict(scheme=sch, alpha=a, region=reg_, event=e.event, lon=e.ev_lon, lat=e.ev_lat, level=lv,
                                      radius_km=d[ok].max() if ok.any() else 0.0))
            rows.append(row)
    R = pd.DataFrame(radii)
    R["area_km2"] = np.pi * R.radius_km ** 2
    prof = {ev: pop_profile(g.lon.iloc[0], g.lat.iloc[0], g.radius_km.max()) for ev, g in R[R.radius_km > 0].groupby("event")}
    R["pop"] = [prof[ev][1][np.searchsorted(prof[ev][0], r, side="right")] if r > 0 else 0.0 for ev, r in zip(R.event, R.radius_km)]
    A = pd.DataFrame(rows)
    for lv in (6, 5):
        g = R[R.level == lv].groupby(["scheme", "alpha", "region"], dropna=False)
        agg = pd.DataFrame({f"area{lv}_total_km2": g.area_km2.sum(), f"area{lv}_mean_km2": g.area_km2.mean(),
                            f"pop{lv}_total": g["pop"].sum(), f"pop{lv}_mean": g["pop"].mean(),
                            f"pop{lv}_median": g["pop"].median()}).reset_index()
        A = A.merge(agg, on=["scheme", "alpha", "region"], how="left")
    R.drop(columns=["lon", "lat"]).to_csv(HERE / out, index=False)
    return A


def r1_tables(U):
    """Summary with status shares, Holm counts, paired tests against RegimeCRC (NSHM) on identical events, and the
    induced / other split of CEUS units (EQ5: induced = epicentre in Oklahoma, Kansas or Texas)."""
    rows, pairs = [], []
    for (sch, a), u in U.groupby(["scheme", "alpha"], dropna=False, sort=False):
        s = summarise(u, "audit", "loss", "lam", a if np.isfinite(a) else 0.1, status="status")
        s["eff_target"] = u.groupby("audit").eff_target.mean().reindex(s.audit).to_numpy()
        if np.isfinite(a):
            t = above_alpha_test(u, "audit", a).set_index("audit")
            s["p_t_holm"] = t.p_t_holm.reindex(s.audit).to_numpy()
            ref = U[(U.scheme == "RegimeCRC (NSHM)") & (U.alpha == a)]
            if sch != "RegimeCRC (NSHM)":
                pairs.append(paired_test(u, ref, "audit", "event").assign(a=sch, b="RegimeCRC (NSHM)", alpha=a))
        rows.append(s.assign(scheme=sch, alpha=a))
    S = pd.concat(rows, ignore_index=True)
    P = pd.concat(pairs, ignore_index=True) if pairs else pd.DataFrame()
    c = U[U.region == "CEUS"].assign(kind=lambda d: np.where(d.place.str.contains("Oklahoma|Kansas|Texas"), "induced (OK/KS/TX)", "other"))
    I = c.groupby(["scheme", "alpha", "kind"], dropna=False).agg(units=("event", "size"), deferred=("lam", lambda x: int(x.isna().sum())),
                                                               mean_loss=("loss", "mean")).reset_index()
    return S, P, I


def main():
    b = load()
    print(f"{b.event.nunique()} events, {len(b):,} boxes (>= {MIN_RESP} responses); CRC floor = {min_units(ALPHA)} past units")
    b["reg_national"] = "CONUS"
    b["reg_expert"] = west_ceus(b.lon, b.lat, "2018")                    # NSHM 1996-2018 boundary, by box location
    b["reg_104w"] = west_ceus(b.lon, b.lat, "104W")
    b["reg_nshm23"] = west_ceus(b.lon, b.lat, "2023")
    b["reg_epicentre"] = west_ceus(b.ev_lon, b.ev_lat, "2018")          # one region per event (NSHM / ShakeMap practice)
    # data-driven regimes from the learning period only
    cx_cy = grid_cells(b.x, b.y, CELL_M); b["cx"], b["cy"] = cx_cy[:, 0], cx_cy[:, 1]
    learn = b[b.time < LEARN_UNTIL]
    # GeoRegime spatial-regime regression: regimes where the IPE error has its own relation to log distance and magnitude;
    # p = largest number of regimes that each hold >= 3 learning-period events (estimability); the CRC floor acts at decision time
    gl = learn.assign(logd=np.log10(learn.dist_km.clip(lower=1)))[["cx", "cy", "logd", "mag", "r", "event"]]
    p_flat, cv_flat = select_n_regimes(gl, ["logd", "mag"], "r", "event", p_max=P_MAX, min_units_regime=3)
    cv_flat.to_csv(HERE / "p_selection_flat.csv", index=False)
    print(f"flat GeoRegime: p chosen by CV = {p_flat}")
    geo_cells = georegime_partition(gl, ["logd", "mag"], "r", "event", min_units_regime=3, p_max=p_flat)
    b["reg_georegime"] = assign_nearest(geo_cells, b.cx.to_numpy(), b.cy.to_numpy(), max_dist=MAP_DIST)
    geo_cells.to_csv(HERE / "georegime_cells.csv", index=False)
    print(f"GeoRegime regimes learned on {learn.event.nunique()} events before {LEARN_UNTIL.year}: {geo_cells.region.nunique()} regimes "
          f"on {len(geo_cells)} cells; boxes per regime ({OUTSIDE} = outside the map) {b.reg_georegime.value_counts().to_dict()}")

    out = []
    # A: label-free schemes, scored from 2007 (all earlier events calibrate)
    for col, name in (("reg_national", "national"), ("reg_expert", "expert West/CEUS")):
        out.append(run_scheme(b, col, name, lambda u: u.time >= SCORE_FROM).assign(design="A: score 2007-2024"))
    # S: boundary sensitivity, scored like A (audit stays the NSHM 2018 boundary by box location)
    for col, name in (("reg_104w", "expert, 104 W meridian"), ("reg_nshm23", "expert, NSHM 2023 boundary"),
                      ("reg_epicentre", "expert, NSHM 2018 by epicentre")):
        out.append(run_scheme(b, col, name, lambda u: u.time >= SCORE_FROM).assign(design="S: score 2007-2024"))
    # B: all schemes scored on 2016-2024; GeoRegime strict = calibrated only on events after the learning period
    for col, name in (("reg_national", "national"), ("reg_expert", "expert West/CEUS")):
        out.append(run_scheme(b, col, name, lambda u: u.time >= LEARN_UNTIL).assign(design="B: score 2016-2024"))
    out.append(run_scheme(b, "reg_georegime", "GeoRegime regimes (strict)", lambda u: u.time >= LEARN_UNTIL,
                          calib_mask_fn=lambda u: u.time >= LEARN_UNTIL).assign(design="B: score 2016-2024"))
    Us = pd.concat(out, ignore_index=True)                        # box-location designs: sensitivity and GeoRegime ablation
    Us.to_csv(HERE / "units_sensitivity.csv", index=False)
    rows = []
    for (design, scheme), d in Us.groupby(["design", "scheme"]):
        s = summarise(d, "audit", "loss", "lam", ALPHA)
        s.insert(0, "scheme", scheme); s.insert(0, "design", design); rows.append(s)
    pd.concat(rows, ignore_index=True).to_csv(HERE / "summary_sensitivity.csv", index=False)

    U, bR, pred = r1_event_units(b, ALPHAS_R1)                     # R1 primary: events by epicentre, identical units
    U.to_csv(HERE / "units.csv", index=False)
    S, P, I = r1_tables(U)
    S.to_csv(HERE / "summary.csv", index=False); P.to_csv(HERE / "paired.csv", index=False); I.to_csv(HERE / "eq5_induced.csv", index=False)
    A = decision_and_area(U, bR, pred)
    A.to_csv(HERE / "eq2_eq3_decision_area.csv", index=False)
    pd.set_option("display.width", 250)
    print(S.round(4).to_string(index=False)); print(A.round(3).to_string(index=False)); print(I.round(3).to_string(index=False))
    if len(P):
        print(P[["a", "alpha", "audit", "n_paired", "mean_a", "mean_b", "diff", "p_t_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
