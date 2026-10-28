"""EXP-004: RegimeCRC for an at-discovery large-fire flag (FPA FOD 7th ed., CONUS, 1992-2024).

Decision: when a wildfire is discovered, flag it for escalated initial attack if the predicted probability that it
becomes large (>= 100 acres) satisfies p >= 1 - lambda. Loss of a unit = share of the unit's large fires that were NOT
flagged (required margin r = 1 - p of each large fire; L(lambda) = share with r > lambda); cost = share of small fires
flagged. alpha = 0.1.

Predictor: XGBoost classifier (fixed settings, no tuning) trained once on 1992-2001 and frozen;
features known at discovery: location, day of year, gridMET weather on the day before
discovery (erc, bi, fm1000, vpd, vs, th). Units are GACC-years (operational partition: NIFC Geographic Area
Coordination Centers). Calibration uses only years after the training period (2002+), strictly earlier than the
scored year; scored 2015-2024. Schemes: national (one threshold per year from pooled CONUS years), GACC (the expert/operational
partition, used as is), and GeoRegime learned on the training years as if no expert partition existed (ablation).

Input: <data root>/fpa_fod/fod_features.parquet (build.py). Outputs (this folder): units.csv, summary.csv, run_out.txt.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from regimecrc import step_curve, crc_threshold, threshold, summarise, min_units, effective_target, above_alpha_test, paired_test, summarise_weighted, unit_status

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "fpa_fod"
ALPHA = 0.10                                         # legacy single level (GeoRegime ablation, figures); R1 runs ALPHAS
ALPHAS = (0.10, 0.15, 0.20, 0.25, 0.30)               # R1 FI1; the main-text alpha is fixed by the user (C6)
GRID = np.unique(np.r_[np.linspace(0, 0.99, 991), 1 - np.geomspace(1e-2, 1e-5, 200), 1.0])   # R1 FI6: dense near 1
TRAIN = (1992, 2001)
CALIB_FROM, SCORE_FROM = 2002, 2015
TARGET = "large100"
NUM = ["LATITUDE", "LONGITUDE", "DISCOVERY_DOY", "erc", "bi", "fm1000", "vpd", "vs", "th"]
CAT = []        # R2-FI1 (2026-10-14): reporting agency and land owner removed (they describe how a fire entered FOD,
                # not what is known at discovery); pre-R2 outputs kept as *_preR2.csv
CELL_M = 100_000.0                                   # GeoRegime cells (EPSG 5070)


def _features(f):
    X = f[NUM].copy()
    for c in CAT:
        X[c] = f[c].astype("category")                  # category levels from the full table: labels only, no outcome information
    return X


def _clf(X):
    return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=1.0, colsample_bytree=1.0,
                         tree_method="hist", enable_categorical=True, eval_metric="logloss", random_state=0, n_jobs=8)


def fit_predict(f: pd.DataFrame) -> np.ndarray:
    X = _features(f)
    tr = f.FIRE_YEAR.between(*TRAIN).to_numpy()
    clf = _clf(X).fit(X[tr], f[TARGET][tr])
    p = clf.predict_proba(X)[:, 1]
    oos = f.FIRE_YEAR.to_numpy() > TRAIN[1]
    print(f"classifier trained on {tr.sum():,} fires {TRAIN[0]}-{TRAIN[1]}; AUC in-sample {roc_auc_score(f[TARGET][tr], p[tr]):.3f}, "
          f"out-of-sample {CALIB_FROM}-2024 {roc_auc_score(f[TARGET][oos], p[oos]):.3f}", flush=True)
    return p


def oof_training(f: pd.DataFrame, n_folds: int = 5) -> np.ndarray:
    """Out-of-fold probabilities for the training years (folds = blocks of years); NaN outside the training period.
    They feed regime discovery only (structure fold), so learned regimes never see calibration years."""
    X = _features(f); years = np.arange(TRAIN[0], TRAIN[1] + 1)
    fold = {y: k % n_folds for k, y in enumerate(years)}
    out = np.full(len(f), np.nan)
    tr = f.FIRE_YEAR.between(*TRAIN).to_numpy(); fy = f.FIRE_YEAR.map(fold).to_numpy()
    for k in range(n_folds):
        fit, held = tr & (fy != k), tr & (fy == k)
        out[held] = _clf(X).fit(X[fit], f[TARGET][fit]).predict_proba(X[held])[:, 1]
    print(f"out-of-fold training AUC {roc_auc_score(f[TARGET][tr], out[tr]):.3f}", flush=True)
    return out


def run_georegime(f: pd.DataFrame, parent_col: str, name: str):
    """GeoRegime regimes inside each top-level region (GACC, or CONUS when no expert partition is used).

    Structure fold = training years with out-of-fold probabilities: per 100 km cell, Y = large - p (mean residual),
    X = logit(p) and erc; p chosen by 5-fold year-blocked CV. Learned sub-regimes calibrate on 2002+ (the structure
    never saw these years) and fall back to the top-level region when they have < 9 earlier units or a place is off
    the learned map. Units = sub-regime x year; audit = GACC of the fires.
    """
    from regimecrc import nested_georegimes, assign_nested, time_forward_nested, OUTSIDE
    tr = f.FIRE_YEAR.between(*TRAIN).to_numpy()
    st = f[tr].assign(resid=f[TARGET][tr].astype(float) - f.p_oof[tr],
                      logit=np.log(f.p_oof[tr].clip(1e-4, 1 - 1e-4) / (1 - f.p_oof[tr].clip(1e-4, 1 - 1e-4))))
    st = st.dropna(subset=["erc"])
    cells = nested_georegimes(st, parent_col, ["logit", "erc"], "resid", "FIRE_YEAR", select_p=True, p_max=6,
                              min_units_regime=3, min_rows_cell=30)
    print(f"{name}: sub-regimes chosen by CV per top-level region: {cells.attrs['p_selected']}", flush=True)
    cells.to_csv(HERE / f"georegime_cells_{parent_col}.csv", index=False)
    sub = assign_nested(cells, f[parent_col].to_numpy(), f.cx.to_numpy(), f.cy.to_numpy(), max_dist=1.5)
    unsplit = [par for par, p in cells.attrs["p_selected"].items() if p == 1]
    sub[np.isin(f[parent_col].to_numpy(), unsplit)] = OUTSIDE             # an unsplit region is used as a whole
    g = f.assign(sub=sub.astype(int))
    cu, CC, small = unit_curves(g, [parent_col, "sub", "FIRE_YEAR"])
    pu, PC, _ = unit_curves(g, [parent_col, "FIRE_YEAR"])
    lam, loss, level = time_forward_nested(cu.FIRE_YEAR.to_numpy(), cu["sub"].to_numpy(), cu[parent_col].to_numpy(), CC,
                                           pu.FIRE_YEAR.to_numpy(), pu[parent_col].to_numpy(), PC, GRID, ALPHA,
                                           calib=(cu.FIRE_YEAR >= CALIB_FROM).to_numpy(), p_calib=(pu.FIRE_YEAR >= CALIB_FROM).to_numpy(),
                                           score=(cu.FIRE_YEAR >= SCORE_FROM).to_numpy())
    # thresholds come from (top region, sub-regime, year); losses are audited on (GACC, top region, sub-regime, year)
    th = cu.assign(lam=lam, level=level)[[parent_col, "sub", "FIRE_YEAR", "lam", "level"]]
    keys = ["gacc"] + ([parent_col] if parent_col != "gacc" else []) + ["sub", "FIRE_YEAR"]
    su, SC, small = unit_curves(g, keys)
    su = su.merge(th, on=[parent_col, "sub", "FIRE_YEAR"], how="left")
    ok = np.isfinite(su.lam.to_numpy())
    idx = np.searchsorted(GRID, np.where(ok, su.lam.to_numpy(), 0.0))
    su["loss"] = np.where(ok, SC[np.arange(len(su)), idx], np.nan)
    su["cost"] = [(s_ >= 1 - l).mean() if np.isfinite(l) else np.nan for s_, l in zip(small, su.lam)]
    out = su.assign(scheme=name, audit=su.gacc)
    out = out[out.FIRE_YEAR >= SCORE_FROM]
    print(f"{name}: units at sub-regime / top level / deferred:", out.level.value_counts().to_dict(), flush=True)
    return out


def unit_curves(f: pd.DataFrame, by, with_big=False):
    """Loss curves of units = groups of `by`: share of large fires with 1 - p > lambda; plus small-fire p for the cost
    (and large-fire p with with_big)."""
    rows, curves, small, bigp = [], [], [], []
    for key, d in f.groupby(by):
        big = d[d[TARGET]]
        if len(big) == 0:
            continue
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(zip(by, key), n_large=len(big), n_fires=len(d)))
        curves.append(step_curve(1.0 - big.p.to_numpy(), GRID))
        small.append(d.loc[~d[TARGET], "p"].to_numpy()); bigp.append(big.p.to_numpy())
    if with_big:
        return pd.DataFrame(rows), np.array(curves), small, bigp
    return pd.DataFrame(rows), np.array(curves), small


def run_scheme(f, scheme, rule="crc", infeasible="defer", lag=0, curves=None):
    """Score GACC-years; calibrate with earlier post-training units of the scheme's regime (national = one CONUS unit per
    year, or own GACC). rule 'crc' or 'plugin' (R1 C1); infeasible as in regimecrc.crc_threshold; lag = extra years
    before a year's labels can be used (R1 FI7: lag 1 = calibrate on FIRE_YEAR <= y - 2). Decision units per GACC-year:
    fires flagged, large fires caught and small fires flagged."""
    su, SC, small, big = curves if curves is not None else unit_curves(f, ["gacc", "FIRE_YEAR"], with_big=True)
    if scheme == "national":
        cu, CC, _ = unit_curves(f, ["FIRE_YEAR"]); cu["regime"] = "CONUS"; su = su.assign(regime="CONUS")
    else:
        cu, CC = su.copy(), SC; cu["regime"] = cu.gacc; su = su.assign(regime=su.gacc)
    out = []
    for i in np.where(su.FIRE_YEAR >= SCORE_FROM)[0]:
        y, g = su.FIRE_YEAR[i], su.regime[i]
        past = ((cu.FIRE_YEAR >= CALIB_FROM) & (cu.FIRE_YEAR + lag < y) & (cu.regime == g)).to_numpy()
        lam = threshold(CC[past], GRID, ALPHA, rule=rule, infeasible=infeasible)
        ok = np.isfinite(lam)
        loss = SC[i, np.searchsorted(GRID, lam)] if ok else np.nan
        cost = (small[i] >= 1 - lam).mean() if ok else np.nan
        caught = int((big[i] >= 1 - lam).sum()) if ok else 0
        fs = int((small[i] >= 1 - lam).sum()) if ok else 0
        status = str(unit_status([lam], GRID[-1])[0])                         # exact grid end (CODE-2)
        out.append(dict(su.iloc[i][["gacc", "FIRE_YEAR", "n_large", "n_fires"]], scheme=scheme, lam=lam, loss=loss,
                        cost=cost, n_calib=int(past.sum()), audit=su.gacc[i], status=status, caught=caught,
                        small_flagged=fs, flagged=caught + fs, eff_target=float(effective_target(ALPHA, int(past.sum())))))
    return pd.DataFrame(out)


SCHEMES = (("national", "crc", "Global CRC"), ("GACC", "crc", "RegimeCRC (GACC)"),
           ("GACC", "plugin", "GACC plug-in"), ("national", "plugin", "National plug-in"))


def score_all(f, alphas, lag=0, label=""):
    """Units of the four schemes at every alpha (R1). CRC uses infeasible='conservative' (flag all, non-informative)."""
    global ALPHA
    curves = unit_curves(f, ["gacc", "FIRE_YEAR"], with_big=True)
    out = []
    for a in alphas:
        ALPHA = a
        for scheme, rule, name in SCHEMES:
            out.append(run_scheme(f, scheme, rule, "conservative", lag, curves).assign(scheme=name + label, alpha=a))
    ALPHA = 0.10
    return pd.concat(out, ignore_index=True)


def summary_table(U):
    rows = []
    for (scheme, a), d in U.groupby(["scheme", "alpha"], sort=False):
        for part in (d, d.assign(audit="ALL")):
            s = summarise(part, "audit", "loss", "lam", a, status="status")
            g = part.groupby("audit")
            s["mean_cost"] = g.cost.mean().reindex(s.audit).to_numpy()
            s["eff_target"] = g.eff_target.mean().reindex(s.audit).to_numpy()
            yrs = part.FIRE_YEAR.nunique()
            s["flagged_per_year"] = (g.flagged.sum() / yrs).reindex(s.audit).to_numpy()
            s["caught_per_year"] = (g.caught.sum() / yrs).reindex(s.audit).to_numpy()
            s["large_per_year"] = (g.n_large.sum() / yrs).reindex(s.audit).to_numpy()
            s["fires_per_year"] = (g.n_fires.sum() / yrs).reindex(s.audit).to_numpy()
            s["precision"] = (g.caught.sum() / g.flagged.sum().replace(0, np.nan)).reindex(s.audit).to_numpy()
            s["lift"] = s.precision / (g.n_large.sum() / g.n_fires.sum()).reindex(s.audit).to_numpy()
            rows.append(s.assign(scheme=scheme, alpha=a))
    return pd.concat(rows, ignore_index=True).drop_duplicates(["scheme", "alpha", "audit"])


def baseline_tables(U, S):
    """Regions above alpha (point estimate, Holm one-sided t), status shares, decision units, frontier, paired tests
    against RegimeCRC (GACC) on identical GACC-years; intervals clustered by year (summarise_weighted)."""
    rows, pairs = [], []
    for (scheme, a), d in U.groupby(["scheme", "alpha"], sort=False):
        r = S[(S.scheme == scheme) & (S.alpha == a) & (S.audit != "ALL")]; al = S[(S.scheme == scheme) & (S.alpha == a) & (S.audit == "ALL")].iloc[0]
        t = above_alpha_test(d, "gacc", a)
        cl = summarise_weighted(d, "gacc", "FIRE_YEAR", "loss")
        cl = cl[cl.gacc != "ALL"]                                                 # regional rows only (CODE-3 adds a pooled row)
        rows.append(dict(scheme=scheme, alpha=a, pooled_risk=al.mean_loss, worst_region=r.loc[r.mean_loss.idxmax(), "audit"],
                         worst_risk=r.mean_loss.max(), above_point=int((r.mean_loss > a).sum()), above_holm=int((t.p_t_holm < 0.05).sum()),
                         above_ci_clustered=int((cl.ci_lo > a).sum()), share_certified=al.share_certified,
                         share_non_informative=al.share_non_informative, share_deferred=al.share_deferred, eff_target=al.eff_target,
                         small_flagged_share=d.small_flagged.sum() / (d.n_fires - d.n_large).sum(), flagged_per_year=al.flagged_per_year,
                         caught_per_year=al.caught_per_year, precision=al.precision, lift=al.lift))
        ref = U[(U.scheme == "RegimeCRC (GACC)") & (U.alpha == a)]
        if scheme != "RegimeCRC (GACC)":
            pairs.append(paired_test(d, ref, "gacc", "FIRE_YEAR").assign(a=scheme, b="RegimeCRC (GACC)", alpha=a))
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True)


def main():
    f = pd.read_parquet(DATA / "fod_features.parquet")
    print(f"{len(f):,} CONUS fires, {f[TARGET].sum():,} >= 100 ac; CRC floor = {min_units(ALPHA)} earlier units", flush=True)
    f["p"] = fit_predict(f)
    f["p_oof"] = oof_training(f)
    from pyproj import Transformer
    x, y = Transformer.from_crs(4326, 5070, always_xy=True).transform(f.LONGITUDE.to_numpy(), f.LATITUDE.to_numpy())
    f["cx"], f["cy"] = np.floor(x / CELL_M).astype(int), np.floor(y / CELL_M).astype(int)
    f["conus"] = "CONUS"
    U = score_all(f, ALPHAS)
    G = run_georegime(f, "conus", "GeoRegime (no expert)").assign(alpha=0.10)   # ablation at alpha 0.1 (p = 1, = national)
    U = pd.concat([U, G], ignore_index=True)
    U.to_csv(HERE / "units.csv", index=False)
    S = summary_table(U[U.scheme != "GeoRegime (no expert)"])
    S.to_csv(HERE / "summary.csv", index=False)
    Bt, Pt = baseline_tables(U[U.scheme != "GeoRegime (no expert)"], S)
    Bt.to_csv(HERE / "summary_baselines.csv", index=False); Pt.to_csv(HERE / "paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(Bt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
