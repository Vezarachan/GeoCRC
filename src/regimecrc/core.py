"""Core of RegimeCRC: event loss curves, the CRC threshold, and time-forward calibration within regimes.

Notation
--------
A *unit* is the exchangeable object of the guarantee: an event, a season, a region-year, or an event-regime pair.
Every loss used here is a (weighted) share of sub-units whose *required margin* exceeds the decision parameter:

    L_u(lam) = sum_j w_j 1{ r_j > lam } / sum_j w_j

where r_j is how much the action must be loosened for sub-unit j to be covered, for example
    one-sided exceedance  r_j = truth_j - prediction_j          (earthquake MMI, PM2.5, yield shortfall)
    miss of a positive    r_j = 1 - p_j for positives j       (a fire flagged when p_j >= 1 - lam)
so L_u is non-increasing in lam and bounded by B = 1.

CRC threshold (Angelopoulos et al. 2024) on n past units:
    lam_hat = min{ lam : (sum_u L_u(lam) + B) / (n + 1) <= alpha }
which needs n >= B / alpha - 1 past units to be feasible (9 units at alpha = 0.1, B = 1).

Two outcomes are not a certified threshold, and they are kept apart (R1, C7):
    deferred         fewer past units than the floor B/alpha - 1: the decision returns to people (lam = NaN);
    non-informative  enough past units, but no grid value meets the target: the most conservative action (the end of the
                     grid: always alert, flag every fire, the largest margin). With infeasible="defer" (the default, as
                     before R1) such units are returned as NaN like a deferral; infeasible="conservative" returns the end
                     of the grid so that the unit is scored and can be counted as non-informative.
Baseline (R1, C1): the regional plug-in rule takes the smallest lam whose mean past loss is <= alpha (no +B, no floor).

Units without a loss (R6 X1, CODE-1): a unit with no sub-unit of the kind the loss counts (a region-year without floods)
has a NaN loss curve. Such units never enter calibration; callers remove them on purpose with has_loss() in `calib`,
and the threshold functions raise an error on non-finite curves instead of propagating NaN.
"""
from __future__ import annotations
from typing import Optional, Sequence
import numpy as np

OUTSIDE = -1   # regime label of places outside the learned regime map: no regime evidence, always deferred


def min_units(alpha: float, B: float = 1.0) -> int:
    """Smallest number of past units for which the CRC threshold can exist."""
    return int(np.ceil(B / alpha - 1 - 1e-12))


def step_curve(r: np.ndarray, grid: np.ndarray, w: Optional[np.ndarray] = None) -> np.ndarray:
    """L(lam) = weighted share of r > lam on `grid` (non-increasing, in [0, 1])."""
    r = np.asarray(r, float)
    if r.size == 0:
        return np.full(len(grid), np.nan)
    w = np.ones_like(r) if w is None else np.asarray(w, float)
    rs = np.sort(r); ws = w[np.argsort(r)]
    tail = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])      # weight of r >= rs[k]
    k = np.searchsorted(rs, grid, side="right")                        # first index with r > lam
    return tail[k] / w.sum()


def has_loss(curves: np.ndarray) -> np.ndarray:
    """Units whose loss curve is finite everywhere (False = no loss, e.g. a region-year without floods)."""
    curves = np.asarray(curves, float)
    return np.isfinite(curves).all(axis=1) if curves.ndim == 2 else np.zeros(0, bool)


def _finite(curves: np.ndarray) -> np.ndarray:
    """CODE-1: past curves must be finite; units without a loss are excluded by the caller, never silently."""
    curves = np.asarray(curves, float)
    if curves.size and not np.isfinite(curves).all():
        raise ValueError("non-finite loss curve among calibration units: exclude units without a loss (has_loss) from calib")
    return curves


def crc_threshold(curves: np.ndarray, grid: np.ndarray, alpha: float, B: float = 1.0, infeasible: str = "defer") -> float:
    """CRC threshold from past unit loss curves (n_units, n_grid).

    NaN below the floor (deferral). When no grid value is feasible: NaN with infeasible="defer" (default, legacy) or the
    end of the grid (most conservative action, non-informative) with infeasible="conservative"."""
    curves = _finite(curves)
    n = len(curves)
    if n < min_units(alpha, B):
        return np.nan
    infl = (curves.sum(0) + B) / (n + 1)
    ok = infl <= alpha
    if ok.any():
        return float(grid[ok.argmax()])
    return float(grid[-1]) if infeasible == "conservative" else np.nan


def plugin_threshold(curves: np.ndarray, grid: np.ndarray, alpha: float) -> float:
    """Plug-in baseline: smallest lam whose mean past loss is <= alpha (no +B, no floor).

    NaN only without past units; the end of the grid (non-informative) if no grid value meets alpha."""
    curves = _finite(curves)
    if len(curves) == 0:
        return np.nan
    ok = curves.mean(0) <= alpha
    return float(grid[ok.argmax()]) if ok.any() else float(grid[-1])


def threshold(curves, grid, alpha, B: float = 1.0, rule: str = "crc", infeasible: str = "defer") -> float:
    """Threshold under a calibration rule: 'crc' (CRC with +B and the floor) or 'plugin' (mean past loss <= alpha)."""
    if rule == "crc":
        return crc_threshold(curves, grid, alpha, B, infeasible)
    if rule == "plugin":
        return plugin_threshold(curves, grid, alpha)
    raise ValueError(f"unknown rule {rule!r}")


def time_forward(time: Sequence, regime: Sequence, curves: np.ndarray, grid: np.ndarray, alpha: float,
                 calib: Optional[np.ndarray] = None, score: Optional[np.ndarray] = None, B: float = 1.0,
                 avail: Optional[Sequence] = None, rule: str = "crc", infeasible: str = "defer"):
    """Time-forward RegimeCRC.

    For every unit u to be scored, the threshold uses only units whose label was available before the decision,
    avail < time[u] (avail defaults to time: labels known at once), of the same regime, with calib == True.
    Units in regime OUTSIDE are always deferred.
    Ties in time are treated as not yet observed (a unit never calibrates another unit with the same time stamp).
    `rule` = 'crc' (default) or 'plugin' (baseline); `infeasible` as in crc_threshold.
    Units without a loss (NaN curve) must be left out of `calib` by the caller (has_loss); they can still be scored,
    which gives them a threshold (and a cost) but a NaN loss.

    Returns lam (NaN = deferred) and realised loss (NaN where deferred or without a loss) for every unit with score == True.
    """
    time = np.asarray(time); regime = np.asarray(regime); curves = np.asarray(curves, float)
    n = len(time)
    calib = np.ones(n, bool) if calib is None else np.asarray(calib, bool)
    score = np.ones(n, bool) if score is None else np.asarray(score, bool)
    avail = time if avail is None else np.asarray(avail)
    lam = np.full(n, np.nan); loss = np.full(n, np.nan)
    for u in np.where(score)[0]:
        if regime[u] == OUTSIDE:
            continue
        past = calib & (avail < time[u]) & (regime == regime[u])
        lam[u] = threshold(curves[past], grid, alpha, B, rule, infeasible)
        if np.isfinite(lam[u]):
            loss[u] = curves[u, np.searchsorted(grid, lam[u])]
    return lam, loss


def time_forward_nested(time, child, parent, curves, p_time, p_parent, p_curves, grid, alpha,
                        calib=None, p_calib=None, score=None, B=1.0, min_child=None, avail=None, p_avail=None,
                        rule="crc", infeasible="defer"):
    """Two-level time-forward RegimeCRC: learned sub-regimes inside a label-free partition.

    Child units (e.g. event x learned sub-regime) are certified with earlier child units of the same sub-regime that
    pass `calib` (units independent of the data that drew the sub-regimes). If there are fewer than `min_child` of them
    (default B/alpha - 1; a larger value avoids the very conservative thresholds of a regime at the bare floor),
    or the place is OUTSIDE the learned map, the unit falls back to earlier parent units (e.g. event x expert region)
    of the same parent that pass `p_calib`; if those are too few as well, it is deferred. The level is chosen from unit
    counts only, never from losses (cf. hierarchical scale selection by effective sample size): a child level with enough
    units whose threshold is infeasible (infeasible='defer') is deferred, not passed to the parent (CODE-4).
    Label availability as in time_forward: a child unit calibrates u only if avail < time[u], a parent unit only if
    p_avail < time[u] (defaults: time and p_time, labels known at once). `rule` and `infeasible` as in time_forward.

    Returns lam, loss (NaN = deferred) and level (1 = sub-regime, 2 = parent, 0 = deferred) for units with score.
    """
    time = np.asarray(time); child = np.asarray(child, object); parent = np.asarray(parent, object)
    p_time = np.asarray(p_time); p_parent = np.asarray(p_parent, object)
    curves = np.asarray(curves, float); p_curves = np.asarray(p_curves, float)
    n = len(time)
    calib = np.ones(n, bool) if calib is None else np.asarray(calib, bool)
    p_calib = np.ones(len(p_time), bool) if p_calib is None else np.asarray(p_calib, bool)
    score = np.ones(n, bool) if score is None else np.asarray(score, bool)
    avail = time if avail is None else np.asarray(avail)
    p_avail = p_time if p_avail is None else np.asarray(p_avail)
    lam = np.full(n, np.nan); loss = np.full(n, np.nan); level = np.zeros(n, int)
    for u in np.where(score)[0]:
        past = calib & (avail < time[u]) & (child == child[u])
        if child[u] != OUTSIDE and past.sum() >= (min_child or min_units(alpha, B)):
            lam[u] = threshold(curves[past], grid, alpha, B, rule, infeasible)
            level[u] = 1
        else:
            lam[u] = threshold(p_curves[p_calib & (p_avail < time[u]) & (p_parent == parent[u])], grid, alpha, B, rule, infeasible)
            level[u] = 2
        if np.isfinite(lam[u]):
            loss[u] = curves[u, np.searchsorted(grid, lam[u])]
        else:
            level[u] = 0
    return lam, loss, level


def purity_power(gamma: np.ndarray, target: float = 0.85, p_grid=(1, 2, 3, 4, 6, 8)) -> int:
    """Smallest p whose weighted purity sum(g^(p+1)) / sum(g^p) reaches `target` (RobustGeoCP purity sharpening)."""
    g = np.asarray(gamma, float)
    for p in p_grid:
        if (g ** (p + 1)).sum() / max((g ** p).sum(), 1e-300) >= target:
            return p
    return p_grid[-1]


def time_forward_membership(time, parent, r_boxes, retained, sub_parent, c_time, c_sub, c_curves, p_time, p_parent,
                            p_curves, grid, alpha, c_ok=None, p_ok=None, score=None, parent_rung=True, min_child=None,
                            B=1.0):
    """Time-forward RegimeCRC with soft sub-regime membership (trimmed max over plausible sub-regimes).

    Scored units (e.g. event x label-free parent region) carry box-level required margins r_boxes[u] and a boolean
    matrix retained[u] (boxes x sub-regimes) of the sub-regimes each box plausibly belongs to (membership >= tau, plus
    the most likely one; all sub-regimes of the parent where membership is unknown).
    At the unit's time: lam_k = CRC threshold of sub-regime k from earlier calibration curves (c_ok, e.g. independent of
    the structure fold) when at least `min_child` exist, else the parent threshold; lam_P = parent threshold from earlier
    parent curves (p_ok). Each box gets lam_j = max over its retained sub-regimes of lam_k (and of lam_P if
    parent_rung, the always-on insurance rung). If lam_P is infeasible the unit is deferred.
    Box choice depends on memberships and unit counts only, never on losses.

    Returns per scored unit: mean threshold, realised loss (share of boxes with r > lam_j), and the share of boxes
    whose threshold came from a calibrated sub-regime (NaN where deferred).
    """
    time = np.asarray(time); parent = np.asarray(parent, object); sub_parent = np.asarray(sub_parent, object)
    c_time = np.asarray(c_time); c_sub = np.asarray(c_sub); c_curves = np.asarray(c_curves, float)
    p_time = np.asarray(p_time); p_parent = np.asarray(p_parent, object); p_curves = np.asarray(p_curves, float)
    n, K = len(time), len(sub_parent)
    c_ok = np.ones(len(c_time), bool) if c_ok is None else np.asarray(c_ok, bool)
    p_ok = np.ones(len(p_time), bool) if p_ok is None else np.asarray(p_ok, bool)
    score = np.ones(n, bool) if score is None else np.asarray(score, bool)
    floor = min_child or min_units(alpha, B)
    lam_mean = np.full(n, np.nan); loss = np.full(n, np.nan); child_share = np.full(n, np.nan)
    for u in np.where(score)[0]:
        lp = crc_threshold(p_curves[p_ok & (p_time < time[u]) & (p_parent == parent[u])], grid, alpha, B)
        if not np.isfinite(lp):
            continue
        lam_k = np.full(K, -np.inf); calibrated = np.zeros(K, bool)
        for k in np.where(sub_parent == parent[u])[0]:
            past = c_ok & (c_time < time[u]) & (c_sub == k)
            lk = crc_threshold(c_curves[past], grid, alpha, B) if past.sum() >= floor else np.nan
            calibrated[k] = np.isfinite(lk)
            lam_k[k] = lk if np.isfinite(lk) else lp
        R = np.asarray(retained[u], bool)
        lam_j = np.where(R, lam_k[None, :], -np.inf).max(1)
        from_child = (np.where(R, np.where(calibrated, lam_k, -np.inf)[None, :], -np.inf).max(1) >= lam_j)
        if parent_rung:
            from_child &= lam_j > lp
            lam_j = np.maximum(lam_j, lp)
        r = np.asarray(r_boxes[u], float)
        lam_mean[u], loss[u], child_share[u] = lam_j.mean(), (r > lam_j).mean(), from_child.mean()
    return lam_mean, loss, child_share
