"""EXP-003: RegimeCRC for flood alerts from an LSTM streamflow forecast, HydroBASINS level-3 regions (US and Canada), with
a GeoRegime ablation. Main risk: the share of floods not warned 1-3 days ahead; kept for later: the false alarm ratio.

Forecast and alert rule: at the end of day t the LSTM (train.py) forecasts the highest daily flow of days t+1 ... t+LEAD
(LEAD = 3) from the weather and the observed flow up to t. Alert for basin b on day t if the forecast >= m(lambda)
q2pred_b, where q2pred_b = median annual maximum of the model's own forecasts in water years 1982-1997 (the model-climatology
2-year level, as operational AI flood alerts use return periods of the model's flow). Truth: observed daily flow >= q2obs_b
= median annual maximum observed daily flow in 1982-1997 (about the 2-year flood). Both thresholds are known before any
evaluation year. A flood event (run of days >= q2obs) is warned if an alert was issued 1 to LEAD days before it began. An
alert event (run of alert days s ... e) verifies if the observed flow reaches q2obs on a day it warned of (s+1 ... e+LEAD),
and is a false alarm otherwise; events without any observation in that window are dropped.

Risks (--risk; lambda in [0, 1] on a 101-point grid, each lambda_k maps to a multiplier m_k):
  miss (main)  loss of a unit = share of its flood events not warned 1-LEAD days ahead; a unit without floods has no
               loss (NaN, R6 X1): it never calibrates and is left out of loss means and tests, but its alert days
               count in the cost (alerts in a year without floods are still spent); m runs from 5
               down to 0.1 (log-spaced), the last lambda alerts every day (m = 0), so the loss falls as lambda grows (more
               alerts) and plain CRC applies. Cost reported: days on alert per basin-year, false alarm ratio.
  far          loss = false alarm ratio of the unit's alert events (0 without alerts); m runs from 0.3 up to 5, the last
               lambda issues no alert. The ratio is not monotone in lambda, so CRC uses its monotonised version
               L~(lambda) = max over lambda' >= lambda of L(lambda'), which bounds L (CRC paper, non-monotone risks).
               Cost reported: share of floods not warned.
The windows of alerts issued in the last LEAD days of a water year reach into the next one, so a year's labels are
complete on 3 October.

Schemes (each gives a threshold per basin and water year; all are audited on HydroBASINS region x water year units):
  Global CRC               one threshold, calibrated on all region-years;
  RegimeCRC (HydroBASINS)  one threshold per HydroBASINS level-3 region (expert, label-free);
  GeoRegime (no expert)    regimes learned by GeoRegime on the structure fold 1994-1997 from the out-of-time forecasts of
                           an LSTM trained on 1982-1993 (train.py --tag _s93): target = the risk of the rule m = 1 per
                           basin-year (that model's climatology level from 1982-1993), X = aridity and snow fraction,
                           100 km cells (North America Albers), p by basin-blocked CV (smallest error); a regime calibrates
                           on its own regime-years; places off the learned map, or regimes too thin for CRC, use the
                           Global threshold.
Reference: the uncalibrated rule 'alert at q2' (m = 1).
Calibration on water years >= 1998 (after both LSTM training periods and the structure fold), strictly earlier years
only; scored 2007-2018 (9 earlier years). alpha = 0.1, 0.2, 0.3 and 0.5, the decision maker's tolerance (NWS sets its
flash-flood goals on detection and lead time; EFAS notifications verify about half the time).

    python run.py [--risk miss|far] [--tag _dev] [--rp 5] [--decluster 7] [--obs-only]
Input: <data root>/caravan/pred.parquet, basins.csv, pred_s93.parquet (train.py). Outputs (this folder; suffix _far for
the false alarm ratio): units.csv, summary.csv, georegime_cells.csv, p_selection.csv; log run_out.txt.
"""
from __future__ import annotations
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from regimecrc import (time_forward, time_forward_nested, summarise, min_units, nested_georegimes, assign_nested, OUTSIDE,
                       effective_target, above_alpha_test, paired_test, has_loss)

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
ALPHAS = (0.10, 0.20, 0.30, 0.50)
GRID = np.linspace(0, 1, 101)
MULTS = {"miss": np.r_[np.geomspace(5.0, 0.1, 100), 0.0],                   # m(lambda_k): more alerts as lambda grows; last = every day
         "far": np.r_[np.geomspace(0.3, 5.0, 100), np.inf]}                 # fewer alerts as lambda grows; last = no alerts
CALIB_FROM, SCORE_FROM, TRAIN_WY, STRUCT_WY = 1998, 2007, (1982, 1997), (1994, 1997)
CELL_M, MAP_DIST = 100_000.0, 1.5
LEAD = 3                                                                   # forecast horizon (days), as in train.py
RP = 2                                                                     # flood return period (years); set by --rp
DECLUSTER = 0                                                              # R1 FL9: merge flood runs <= this many days apart
OBS_ONLY = False                                                           # R1 FL8: drop basin-years with < 300 observed days


def water_year(d):
    d = pd.DatetimeIndex(d)
    return np.asarray(d.year + (d.month >= 10))


def runs(a):
    """Start and end indices (inclusive) of runs of True."""
    p = np.r_[False, a, False].astype(np.int8)
    dd = np.diff(p)
    return np.where(dd == 1)[0], np.where(dd == -1)[0] - 1


def window_any(x, s, e, lo=-1, hi=1):
    """Whether x is True anywhere in [s + lo, e + hi] for each run (x boolean, length n)."""
    c = np.r_[0, np.cumsum(x)]
    a, b = np.clip(s + lo, 0, len(x)), np.clip(e + hi + 1, 0, len(x))
    return (c[np.maximum(a, b)] - c[a]) > 0


def alert_events(q, p, q2, q2p, m):
    """Alert events for cut-off m: starts, whether their forecast windows (s+1 ... e+LEAD) hold an observation, and whether
    they hold a flood day."""
    s, e = runs(np.nan_to_num(p, nan=-1) >= m * q2p)
    return s, window_any(np.isfinite(q), s, e, 1, LEAD), window_any(np.nan_to_num(q, nan=-1) >= q2, s, e, 1, LEAD)


def lp3(x, T):
    """T-year flow from annual maxima x: log-Pearson type III, moments of log10 flows, station skew (as in USGS
    Bulletin 17b without regional skew weighting)."""
    from scipy.stats import pearson3, skew
    y = np.log10(np.asarray(x, float)[np.asarray(x, float) > 0])
    if len(y) < 3 or y.std(ddof=1) == 0:
        return np.nan
    return float(10 ** (y.mean() + y.std(ddof=1) * pearson3.ppf(1 - 1 / T, skew(y, bias=False))))


def q2_of(g, wy, years=TRAIN_WY, min_years=10):
    """(observed, simulated) RP-year flows from annual maxima over `years` (years with >= 300 observed days): the median
    for RP = 2 (main), a log-Pearson III fit otherwise. Name kept for the 2-year default."""
    tr = (wy >= years[0]) & (wy <= years[1])
    a = g[tr].groupby(wy[tr]).agg(o=("q_obs", "max"), p=("q_pred", "max"), n=("q_obs", "count"))
    a = a[a.n >= 300]
    if len(a) < min_years:
        return np.nan, np.nan
    if RP == 2:
        return float(a.o.median()), float(a.p.median())
    return lp3(a.o, RP), lp3(a.p, RP)


def basin_counts(g, mult, predictor="lstm"):
    """Per water year (>= CALIB_FROM) and multiplier: alert events, false alarms; flood events, missed ones; alert days.

    predictor 'lstm': alert if the forecast >= m q2pred; 'persistence' (baseline, R1 FL3): alert if the observed flow on
    the issue day >= m q2obs. Alerts, floods and lead windows are computed on the full series and events are then kept by
    the water year of their start (R1 FL1: slicing first gave floods ongoing on 1 Oct 1997 an empty lead window)."""
    wy = water_year(g.date)
    q2, q2p = q2_of(g, wy)
    if not (np.isfinite(q2) and q2p > 0):
        return None
    q = g.q_obs.to_numpy()
    p, scale = (g.q_pred.to_numpy(), q2p) if predictor == "lstm" else (q, q2)
    keep = wy >= CALIB_FROM
    flood = np.nan_to_num(q, nan=-1) >= q2
    years = np.unique(wy[keep]); yi = np.searchsorted(years, wy)
    alerts = np.zeros((len(years), len(mult))); false = np.zeros_like(alerts); missed = np.zeros_like(alerts); days = np.zeros_like(alerts)
    fs, fe = runs(flood)
    if DECLUSTER and len(fs) > 1:                                        # a run starting <= DECLUSTER days after the last ends
        new = np.r_[True, fs[1:] - fe[:-1] > DECLUSTER]                  # joins it (one flood event, onset = first start)
        fs = fs[new]
    fs = fs[keep[fs]]                                                    # floods starting before WY CALIB_FROM are dropped
    floods = np.bincount(yi[fs], minlength=len(years)).astype(float)
    for k, m in enumerate(mult):
        s, known, ver = alert_events(q, p, q2, scale, m)
        ks = keep[s]
        if ks.any():
            np.add.at(alerts[:, k], yi[s[known & ks]], 1)
            np.add.at(false[:, k], yi[s[known & ~ver & ks]], 1)
        on = np.nan_to_num(p, nan=-1) >= m * scale
        days[:, k] = np.bincount(yi[keep], weights=on[keep], minlength=len(years))   # also in years without observations (FL8)
        if len(fs):
            det = window_any(on, fs, fs, -LEAD, -1)                      # alert issued 1-LEAD days ahead
            np.add.at(missed[:, k], yi[fs[~det]], 1)
    nobs = np.bincount(yi[keep], weights=np.isfinite(q[keep]), minlength=len(years))
    return years, alerts, false, floods, missed, days, nobs


def basin_years(P, B, mult, predictor="lstm"):
    """Basin-year table T and count arrays (basin-years x grid): alert events, false alarms, missed floods, alert days."""
    rows, AL, FA, MI, AD = [], [], [], [], []
    for gid, g in P.groupby("gauge_id", sort=False):
        r = basin_counts(g, mult, predictor)
        if r is None:
            continue
        years, al, fa, fl, mi, ad, nobs = r
        for i, y in enumerate(years):
            rows.append((gid, int(y), fl[i], nobs[i])); AL.append(al[i]); FA.append(fa[i]); MI.append(mi[i]); AD.append(ad[i])
    T = pd.DataFrame(rows, columns=["gauge_id", "wy", "floods", "obs_days"]).merge(B, on="gauge_id")
    AL, FA, MI, AD = np.array(AL), np.array(FA), np.array(MI), np.array(AD)
    if OBS_ONLY:                                    # R1 FL8 sensitivity: only basin-years with >= 300 observed days count
        m = (T.obs_days >= 300).to_numpy()
        T, AL, FA, MI, AD = T[m].reset_index(drop=True), AL[m], FA[m], MI[m], AD[m]
    return T, AL, FA, MI, AD


def pool(T, AL, FA, MI, keys, risk):
    """Units = groups of basin-years; loss curves over the grid, monotonised (max over larger lambda; no change for miss).
    Miss: a unit without floods gets a NaN curve (no loss, R6 X1); far: a unit without alerts keeps loss 0."""
    grp = T.groupby(keys).indices
    U = pd.DataFrame(list(grp.keys()), columns=keys)
    if risk == "far":
        den = np.array([AL[i].sum(0) for i in grp.values()]); num = np.array([FA[i].sum(0) for i in grp.values()])
    else:
        num = np.array([MI[i].sum(0) for i in grp.values()])
        den = np.repeat(np.array([T.floods.to_numpy()[i].sum() for i in grp.values()])[:, None], len(GRID), 1)
    L = np.where(den > 0, num / np.maximum(den, 1), 0.0 if risk == "far" else np.nan)
    return U, np.maximum.accumulate(L[:, ::-1], axis=1)[:, ::-1], list(grp.values())


def audit(T, AL, FA, MI, AD, kb, name, risk):
    """Realised loss (the risk), false alarm ratio, alerts, alert days per basin-year and miss share on HydroBASINS region x
    water year units, given each basin-year's grid index kb (-1 = deferred). trivial = every basin at the grid end (no
    alert for far, alerts every day for miss). The false alarm ratio counts alert events (runs of alert days), so very low
    cut-offs that merge alerts into long runs understate the burden; alert days do not."""
    rows = []
    fl_all = T.floods.to_numpy()
    for (reg, wy), i in T.groupby(["region", "wy"]).indices.items():
        k = kb[i]; ok = k >= 0
        if not ok.any():
            rows.append((reg, wy, np.nan, 0.0, np.nan, np.nan, np.nan, np.nan, False, len(i), "deferred")); continue
        ii, kk = i[ok], k[ok]
        al, fa, mi, fl = AL[ii, kk].sum(), FA[ii, kk].sum(), MI[ii, kk].sum(), fl_all[ii].sum()
        far, miss = (fa / al if al > 0 else np.nan), (mi / fl if fl > 0 else np.nan)
        loss = np.nan_to_num(far, nan=0.0) if risk == "far" else miss       # miss: NaN without floods (R6 X1)
        triv = bool((kk == len(GRID) - 1).all())
        rows.append((reg, wy, loss, al, AD[ii, kk].sum() / len(ii), miss, far, float(np.median(MULTS[risk][kk])),
                     triv, len(i), "non_informative" if triv else "certified"))
    u = pd.DataFrame(rows, columns=["region", "wy", "loss", "alerts", "days", "miss", "far", "m", "trivial", "basins", "status"])
    u["lam"] = np.where(u.m.notna(), 1.0, np.nan)                         # marker for summarise: NaN = deferred
    return u[u.wy >= SCORE_FROM].assign(scheme=name, audit=lambda x: x.region)


def k_of(lam):
    lam = np.atleast_1d(lam)
    return np.where(np.isfinite(lam), np.searchsorted(GRID, np.nan_to_num(lam, nan=0.0)), -1)


def georegime_assign(B, risk, sfx):
    """GeoRegime regimes on the structure fold (out-of-time forecasts of the 1982-1993 model for 1994-1997)."""
    f = DATA / "pred_s93.parquet"
    if not f.exists():
        print("GeoRegime skipped: pred_s93.parquet not found (run train.py --basins basins.csv --train-end 1993-09-30 --tag _s93)")
        return None, None
    from pyproj import Transformer
    S = pd.read_parquet(f)
    rows = []
    for gid, g in S.groupby("gauge_id", sort=False):
        wy = water_year(g.date)
        q2, _ = q2_of(g, wy)                                         # observed 2-year flow, 1982-1997 (no calibration year)
        _, q2p = q2_of(g, wy, years=(TRAIN_WY[0], STRUCT_WY[0] - 1), min_years=8)   # this model's climatology, 1982-1993
        if not (np.isfinite(q2) and q2p > 0):
            continue
        st = (wy >= STRUCT_WY[0]) & (wy <= STRUCT_WY[1])
        q, p, w = g.q_obs.to_numpy()[st], g.q_pred.to_numpy()[st], wy[st]
        if risk == "far":
            s, known, ver = alert_events(q, p, q2, q2p, 1.0)
            for y in np.unique(w[s[known]]):
                k = known & (w[s] == y)
                rows.append((gid, int(y), float(np.mean(~ver[k]))))
        else:
            fs, _ = runs(np.nan_to_num(q, nan=-1) >= q2)
            det = window_any(np.nan_to_num(p, nan=-1) >= q2p, fs, fs, -LEAD, -1)
            for y in np.unique(w[fs]):
                rows.append((gid, int(y), float(np.mean(~det[w[fs] == y]))))
    pk = pd.DataFrame(rows, columns=["gauge_id", "wy", "y"])
    x, y = Transformer.from_crs(4326, "ESRI:102008", always_xy=True).transform(B.gauge_lon.to_numpy(), B.gauge_lat.to_numpy())
    B = B.assign(cx=np.floor(x / CELL_M).astype(int), cy=np.floor(y / CELL_M).astype(int), parent="NA")
    for c in ("aridity_FAO_PM", "frac_snow"):
        B[c + "_z"] = (B[c] - B[c].mean()) / B[c].std()
    st = pk.merge(B[["gauge_id", "cx", "cy", "parent", "aridity_FAO_PM_z", "frac_snow_z"]], on="gauge_id")
    cells = nested_georegimes(st, "parent", ["aridity_FAO_PM_z", "frac_snow_z"], "y", "gauge_id", select_p=True, p_max=6,
                              se_rule="argmin", min_units_regime=3, min_rows_cell=10)
    cells.to_csv(HERE / f"georegime_cells{sfx}.csv", index=False)
    cells.attrs["cv"].to_csv(HERE / f"p_selection{sfx}.csv", index=False)
    sub = assign_nested(cells, B.parent.to_numpy(), B.cx.to_numpy(), B.cy.to_numpy(), max_dist=MAP_DIST)
    p = cells.attrs["p_selected"]["NA"]
    if p == 1:
        sub[:] = OUTSIDE
    print(f"GeoRegime: p = {p} on {st.wy.nunique()} structure years, {len(cells)} cells; basins off the learned map: "
          f"{np.mean(sub == OUTSIDE):.1%}", flush=True)
    return pd.Series(sub.astype(int), index=B.gauge_id), p


def k_at(mult, m):
    """Grid index of the multiplier closest to m."""
    return int(np.nanargmin(np.abs(np.where(np.isfinite(mult), mult, np.nan) - m)))


def kb_from(lam_units, idx, n):
    """Grid index per basin-year from unit thresholds and the basin-year indices of each unit (-1 = deferred)."""
    kb = np.full(n, -1)
    for u, i in enumerate(idx):
        kb[i] = k_of(lam_units[u])[0]
    return kb


def n_past(units, regime, calib):
    """Earlier calibration units of the same regime for every unit (for the effective target)."""
    t, r = units.wy.to_numpy(), np.asarray(regime, object)
    return np.array([int((calib & (t < t[u]) & (r == r[u])).sum()) for u in range(len(t))])


def score_schemes(T, arrays, Tp, arrays_p, alphas, risk, sub=None, p=None):
    """Units of every scheme at every alpha (R1). CRC schemes use infeasible='conservative' (no grid value meeting the
    target = always alert, counted as non-informative; deferral only below the floor). R6 X1: calibration (and the floor)
    uses only units with a loss (has_loss); every unit from CALIB_FROM is scored, so years without floods keep their cost.
      Global CRC                      one cut-off; calibration unit = water year, all basins pooled (FL2)
      Global CRC (region-year units)  one cut-off; the 17 region-years of a water year as separate units (pre-R1 Global)
      RegimeCRC (HydroBASINS)         one cut-off per region (region-years)
      Regional plug-in (HydroBASINS)  smallest cut-off with mean past regional loss <= alpha (no +B, no floor) (C1)
      Persistence + RegimeCRC         today's observed flow as the predictor, regional CRC (FL3)
      GeoRegime                       ablation (supplement)
    """
    AL, FA, MI, AD = arrays
    R, Rc, Ri = pool(T, AL, FA, MI, ["region", "wy"], risk)
    Y, Yc, Yi = pool(T, AL, FA, MI, ["wy"], risk)
    Rp, Rpc, Rpi = pool(Tp, *arrays_p[:3], ["region", "wy"], risk)
    scR, scY, scP = (R.wy >= CALIB_FROM).to_numpy(), (Y.wy >= CALIB_FROM).to_numpy(), (Rp.wy >= CALIB_FROM).to_numpy()
    calR, calY, calP = scR & has_loss(Rc), scY & has_loss(Yc), scP & has_loss(Rpc)
    allR = np.full(len(R), "ALL", object)
    npR, npRall, npY = n_past(R, R.region, calR), n_past(R, allR, calR), n_past(Y, np.full(len(Y), "ALL", object), calY)
    if sub is not None:
        G, Gc, Gi = pool(T, AL, FA, MI, ["sub", "wy"], risk)
    out = []
    def put(u, name, alpha, npast):
        u = u.merge(npast, on=["region", "wy"], how="left")
        out.append(u.assign(alpha=alpha, eff_target=effective_target(alpha, u.n_past)))
    for alpha in alphas:
        lam, _ = time_forward(Y.wy.to_numpy(), np.full(len(Y), "ALL", object), Yc, GRID, alpha, calib=calY, score=scY, infeasible="conservative")
        lam_y = dict(zip(Y.wy, lam)); kb = np.array([k_of(lam_y.get(w, np.nan))[0] for w in T.wy])
        put(audit(T, AL, FA, MI, AD, kb, "Global CRC", risk), "Global CRC", alpha, R[["region", "wy"]].assign(n_past=R.wy.map(dict(zip(Y.wy, npY)))))
        for name, reg, npast, rule in (("Global CRC (region-year units)", allR, npRall, "crc"), ("RegimeCRC (HydroBASINS)", R.region.to_numpy(), npR, "crc"),
                                       ("Regional plug-in (HydroBASINS)", R.region.to_numpy(), npR, "plugin")):
            lam, _ = time_forward(R.wy.to_numpy(), reg, Rc, GRID, alpha, calib=calR, score=scR, rule=rule, infeasible="conservative")
            put(audit(T, AL, FA, MI, AD, kb_from(lam, Ri, len(T)), name, risk), name, alpha, R[["region", "wy"]].assign(n_past=npast))
        lam, _ = time_forward(Rp.wy.to_numpy(), Rp.region.to_numpy(), Rpc, GRID, alpha, calib=calP, score=scP, infeasible="conservative")
        put(audit(Tp, *arrays_p, kb_from(lam, Rpi, len(Tp)), "Persistence + RegimeCRC (HydroBASINS)", risk), "", alpha,
            Rp[["region", "wy"]].assign(n_past=n_past(Rp, Rp.region, calP)))
        if sub is not None:
            lam, _, level = time_forward_nested(G.wy.to_numpy(), G["sub"].to_numpy(), np.full(len(G), "ALL", object), Gc,
                                                R.wy.to_numpy(), allR, Rc, GRID, alpha, calib=(G.wy >= CALIB_FROM).to_numpy() & has_loss(Gc),
                                                p_calib=calR, score=(G.wy >= CALIB_FROM).to_numpy(), infeasible="conservative")
            put(audit(T, AL, FA, MI, AD, kb_from(lam, Gi, len(T)), f"GeoRegime (no expert, p = {p})", risk), "", alpha,
                R[["region", "wy"]].assign(n_past=np.nan))
    return out


def summary_table(Ut):
    rows = []
    for (scheme, alpha), dd in Ut.groupby(["scheme", "alpha"], sort=False, dropna=False):
        for part in (dd, dd.assign(audit="ALL")):
            sm = summarise(part, "audit", "loss", "lam", alpha if np.isfinite(alpha) else 0.1, status="status")
            c = part.groupby("audit").agg(trivial=("trivial", "sum"), miss=("miss", "mean"), far=("far", "mean"), days=("days", "mean"), m=("m", "median"),
                                          alerts=("alerts", "sum"), basins=("basins", "max"), eff_target=("eff_target", "mean"))
            rows.append(sm.drop(columns="mean_threshold").merge(c, left_on="audit", right_index=True).assign(scheme=scheme, alpha=alpha))
    return pd.concat(rows, ignore_index=True).drop_duplicates(["scheme", "alpha", "audit"])


def baseline_tables(Ut, S):
    """Per scheme and alpha: pooled and worst-region risk, regions above alpha by point estimate and by Holm (one-sided t,
    the same test for every rule), unit status shares, cost; and paired comparisons with RegimeCRC on identical units."""
    rows, pairs = [], []
    for (scheme, alpha), dd in Ut[Ut.alpha.notna()].groupby(["scheme", "alpha"], sort=False):
        r = S[(S.scheme == scheme) & (S.alpha == alpha) & (S.audit != "ALL")]; al = S[(S.scheme == scheme) & (S.alpha == alpha) & (S.audit == "ALL")].iloc[0]
        t = above_alpha_test(dd, "region", alpha)
        rows.append(dict(scheme=scheme, alpha=alpha, pooled_risk=al.mean_loss, worst_region=r.loc[r.mean_loss.idxmax(), "audit"],
                         worst_risk=r.mean_loss.max(), above_point=int((r.mean_loss > alpha).sum()), above_holm=int((t.p_t_holm < 0.05).sum()),
                         share_certified=al.share_certified, share_non_informative=al.share_non_informative, share_deferred=al.share_deferred,
                         eff_target=al.eff_target, days=al.days, far=al.far))
        ref = Ut[(Ut.scheme == "RegimeCRC (HydroBASINS)") & (Ut.alpha == alpha)]
        if scheme != "RegimeCRC (HydroBASINS)" and not scheme.startswith("Persistence"):
            pairs.append(paired_test(dd, ref, "region", "wy").assign(a=scheme, b="RegimeCRC (HydroBASINS)", alpha=alpha))
    return pd.DataFrame(rows), pd.concat(pairs, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--risk", choices=("miss", "far"), default="miss")
    ap.add_argument("--tag", default="", help="prediction file suffix (e.g. _dev); skips GeoRegime")
    ap.add_argument("--rp", type=int, default=2, help="flood return period in years (2 = main; 5 = sensitivity, suffix _rp5)")
    ap.add_argument("--decluster", type=int, default=0, help="merge flood runs <= N days apart (R1 FL9; suffix _dcN)")
    ap.add_argument("--obs-only", action="store_true", help="drop basin-years with < 300 observed days (R1 FL8; suffix _obs)")
    a = ap.parse_args()
    global RP, DECLUSTER, OBS_ONLY
    RP, DECLUSTER, OBS_ONLY = a.rp, a.decluster, a.obs_only
    risk, tag, sfx = a.risk, a.tag, ("" if a.risk == "miss" else "_far") + ("" if RP == 2 else f"_rp{RP}") + (f"_dc{DECLUSTER}" if DECLUSTER else "") + ("_obs" if OBS_ONLY else "")
    mult = MULTS[risk]
    P = pd.read_parquet(DATA / f"pred{tag}.parquet")
    B = pd.read_csv(DATA / f"basins{tag}.csv", dtype={"region": str})
    T, AL, FA, MI, AD = basin_years(P, B[["gauge_id", "region"]], mult)
    print(f"risk {risk}: {T.gauge_id.nunique()} basins, {T.region.nunique()} regions, water years {T.wy.min()}-{T.wy.max()}; "
          f"CRC floor = {min_units(min(ALPHAS))}-{min_units(max(ALPHAS))} earlier units", flush=True)
    Tp, *arr_p = basin_years(P, B[["gauge_id", "region"]], mult, predictor="persistence")
    sub, p = georegime_assign(B, risk, sfx) if not tag else (None, None)
    if sub is not None:
        T["sub"] = T.gauge_id.map(sub).to_numpy()
    out = score_schemes(T, (AL, FA, MI, AD), Tp, arr_p, ALPHAS, risk, sub, p)
    out.append(audit(T, AL, FA, MI, AD, np.full(len(T), k_at(mult, 1.0)), "alert at q2 (uncalibrated)", risk).assign(alpha=np.nan))
    Ut = pd.concat(out, ignore_index=True)
    Ut.to_csv(HERE / f"units{tag}{sfx}.csv", index=False)
    S = summary_table(Ut)
    S.to_csv(HERE / f"summary{tag}{sfx}.csv", index=False)
    Bt, Pt = baseline_tables(Ut, S)
    Bt.to_csv(HERE / f"summary_baselines{tag}{sfx}.csv", index=False); Pt.to_csv(HERE / f"paired{tag}{sfx}.csv", index=False)
    print(Bt.round(3).to_string(index=False))
    pd.set_option("display.width", 220); pd.set_option("display.max_rows", 300)
    print(S[["alpha", "scheme", "audit", "basins", "units", "deferred", "trivial", "mean_loss", "ci_lo", "ci_hi", "share_loss_gt_0.2",
             "m", "miss", "far", "days", "alerts"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
