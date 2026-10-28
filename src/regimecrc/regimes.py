"""Spatial regimes for RegimeCRC.

A regime is a part of the territory within which past units are pooled for calibration. Two kinds:

* expert regimes: fixed before seeing outcomes (tectonic provinces, ecoregions, agencies, states); label-free.
* data-driven regimes: spatially constrained regionalization of a learning period, with a floor on the number of
  distinct past units in every regime (max-p style; Duque, Anselin & Rey 2012). The floor is the CRC feasibility
  floor B/alpha - 1, so every regime can certify a threshold. Validity requires that the learning period is not
  reused for calibration, or the double use must be reported.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors, kneighbors_graph
from .core import OUTSIDE


def grid_cells(x: np.ndarray, y: np.ndarray, cell_m: float) -> np.ndarray:
    """Integer cell id pairs (cx, cy) for projected coordinates."""
    return np.c_[np.floor(np.asarray(x) / cell_m), np.floor(np.asarray(y) / cell_m)].astype(int)


def floor_regionalization(cells: pd.DataFrame, attr_cols, unit_col: str, floor: int, k_neighbors: int = 6,
                          max_regions: int | None = None) -> np.ndarray:
    """Largest number of spatially contiguous regions such that each holds >= `floor` distinct units.

    cells: one row per (cell, unit) incidence with columns cx, cy, the attributes and the unit id.
    Returns a DataFrame index-aligned label per distinct cell (columns cx, cy, region).
    """
    agg = cells.groupby(["cx", "cy"]).agg({**{c: "mean" for c in attr_cols}})
    units = cells.groupby(["cx", "cy"])[unit_col].apply(set)
    agg = agg.join(units).reset_index()
    XY = agg[["cx", "cy"]].to_numpy(float)
    conn = kneighbors_graph(XY, n_neighbors=min(k_neighbors, len(agg) - 1), include_self=False)
    X = agg[list(attr_cols)].to_numpy(float)
    X = (X - X.mean(0)) / (X.std(0) + 1e-12)
    kmax = max_regions or max(2, len(agg) // 2)
    for k in range(kmax, 0, -1):
        lab = np.zeros(len(agg), int) if k == 1 else AgglomerativeClustering(n_clusters=k, connectivity=conn, linkage="ward").fit_predict(X)
        if all(len(set().union(*agg[unit_col][lab == g])) >= floor for g in range(k)):
            agg["region"] = lab
            return agg.drop(columns=[unit_col])
    agg["region"] = 0
    return agg.drop(columns=[unit_col])


def assign_nearest(region_cells: pd.DataFrame, cx: np.ndarray, cy: np.ndarray, max_dist: float | None = None) -> np.ndarray:
    """Region of the nearest labelled cell for arbitrary cells.

    max_dist (in cell units): cells farther than this from every labelled cell get OUTSIDE (no regime evidence; the
    decision defers there). None assigns every cell to its nearest regime.
    """
    nn = NearestNeighbors(n_neighbors=1).fit(region_cells[["cx", "cy"]].to_numpy(float))
    dist, idx = nn.kneighbors(np.c_[cx, cy].astype(float))
    lab = region_cells.region.to_numpy()[idx[:, 0]]
    return lab if max_dist is None else np.where(dist[:, 0] <= max_dist, lab, OUTSIDE)


def georegime_partition(cells: pd.DataFrame, x_cols, y_col: str, unit_col: str, min_units_regime: int = 3, p_max: int = 8,
                        min_rows_cell: int = 10, min_cells: int | None = None, seed: int = 42, max_iter: int = 2000,
                        select: str = "ssr", balance: bool = False) -> pd.DataFrame:
    """Spatial regimes from the GeoRegime regime-regression algorithm.

    cells: one row per observation (e.g. DYFI box) with columns cx, cy, x_cols, y_col and the unit id (e.g. event).
    Cells with fewer than `min_rows_cell` rows are left out (their error relation is not estimable); cell attributes
    are averaged; Y ~ [1, X] is the regime model (for RegimeCRC: the predictor's error on its drivers).
    GeoRegime keeps, among its restarts, the partition with the smallest total SSR (select="ssr") and does not
    rebalance region sizes (balance=False): hazard error regimes are naturally unequal in size.
    Graph: Gabriel graph of cell centroids (a connected subgraph of the Delaunay triangulation without its long hull
    edges); contiguity is over sampled cells, not over the whole territory.
    Returns the largest p <= p_max for which every regime holds >= `min_units_regime` distinct units: an estimability
    floor (between-unit effects such as magnitude need >= 3 units). The CRC floor B/alpha - 1 is NOT imposed here:
    forcing it merges a data-poor region with unrelated places just to reach the count; it is enforced at decision time,
    where a regime defers until enough earlier units exist. Returns one row per cell (cx, cy, region).
    """
    from libpysal.weights import Gabriel
    from .georegime_core import run_two_stage_kmeans
    cells = cells[np.isfinite(cells[list(x_cols) + [y_col]].to_numpy(float)).all(1)]      # drop rows with missing drivers
    cells = cells[cells.groupby(["cx", "cy"])[y_col].transform("size") >= min_rows_cell]
    agg = cells.groupby(["cx", "cy"]).agg({**{c: "mean" for c in list(x_cols) + [y_col]}})
    agg = agg.join(cells.groupby(["cx", "cy"])[unit_col].apply(set)).reset_index()
    w = Gabriel(agg[["cx", "cy"]].to_numpy(float))
    Z = agg[list(x_cols)].to_numpy(float)
    X = np.c_[np.ones(len(agg)), (Z - Z.mean(0)) / (Z.std(0) + 1e-12)]
    Y = agg[y_col].to_numpy(float)
    min_cells = min_cells or X.shape[1] + 2
    for p in range(p_max, 0, -1):
        if p > 1 and p * min_cells > len(agg):
            continue
        try:
            lab = np.zeros(len(agg), int) if p == 1 else np.asarray(
                run_two_stage_kmeans(X, Y, p=p, w=w, min_size=min_cells, max_iter=max_iter, rand_state=seed,
                                     select=select, balance=balance))
        except ValueError:                                  # too few cells for GeoRegime's initial over-segmentation
            continue
        if all(len(set().union(*agg[unit_col][lab == g])) >= min_units_regime for g in np.unique(lab)):
            agg["region"] = lab
            return agg[["cx", "cy", "region"]]
    agg["region"] = 0
    return agg[["cx", "cy", "region"]]


def select_n_regimes(cells: pd.DataFrame, x_cols, y_col: str, unit_col: str, p_max: int = 6, n_folds: int = 5,
                     seed: int = 0, map_dist: float = 1.5, se_rule: str = "argmin", **kw):
    """Number of regimes by unit-blocked K-fold cross-validation.

    For p = 1..p_max and each fold: GeoRegime regimes and one OLS model y ~ 1 + x_cols per regime are fitted on the
    other folds' units; the held-out units' rows are assigned to regimes by location (nearest learned cell within
    `map_dist`) and predicted; the score is the held-out mean squared error. Unstable partitions predict new units
    poorly and useless ones do not lower the error. Rules:
      se_rule="argmin" (default): the p with the smallest CV error. For regional risk control, merging regimes that
        differ causes regional failure while splitting only costs margin, so no parsimony penalty is added.
      se_rule="paired": smallest p within one standard error of the best, using per-fold differences to the best p.
      se_rule="marginal": classic one-standard-error rule (standard error of the best p's fold errors).
    Uses only the data passed in (the structure fold). Returns (p, table of p, cv_mse, se, se_vs_best).
    """
    cells = cells[np.isfinite(cells[list(x_cols) + [y_col]].to_numpy(float)).all(1)]
    units = cells[unit_col].unique()
    folds = np.random.default_rng(seed).permutation(len(units)) % n_folds
    fold_of = dict(zip(units, folds))
    f = cells[unit_col].map(fold_of).to_numpy()
    X = np.c_[np.ones(len(cells)), cells[list(x_cols)].to_numpy(float)]; y = cells[y_col].to_numpy(float)
    err = np.full((p_max, n_folds), np.nan)
    for k in range(n_folds):
        tr, te = f != k, f == k
        for p in range(1, p_max + 1):
            part = georegime_partition(cells[tr], x_cols, y_col, unit_col, p_max=p, **kw)
            lab_tr = assign_nearest(part, cells.cx.to_numpy()[tr], cells.cy.to_numpy()[tr], max_dist=0)
            lab_te = assign_nearest(part, cells.cx.to_numpy()[te], cells.cy.to_numpy()[te], max_dist=map_dist)
            pred = np.full(te.sum(), np.nan)
            for g in np.unique(part.region):
                beta = np.linalg.lstsq(X[tr][lab_tr == g], y[tr][lab_tr == g], rcond=None)[0]
                pred[lab_te == g] = X[te][lab_te == g] @ beta
            ok = np.isfinite(pred)                          # same rows for every p: the learned cell set does not depend on p
            err[p - 1, k] = np.mean((y[te][ok] - pred[ok]) ** 2)
    mse, se = err.mean(1), err.std(1, ddof=1) / np.sqrt(n_folds)
    best = int(np.nanargmin(mse))
    if se_rule == "argmin":                                 # smallest CV error (no parsimony penalty)
        se_d = np.zeros(p_max)
        p_sel = best + 1
    elif se_rule == "paired":
        # fold errors share large unit effects (e.g. a drought season in one fold); compare each p with the best p by the
        # standard error of their per-fold differences, so common fold effects cancel
        diff = err - err[best]
        se_d = diff.std(1, ddof=1) / np.sqrt(n_folds)
        p_sel = int(np.where(diff.mean(1) <= se_d)[0].min()) + 1
    else:
        se_d = np.full(p_max, se[best])
        p_sel = int(np.where(mse <= mse[best] + se[best])[0].min()) + 1
    return p_sel, pd.DataFrame({"p": np.arange(1, p_max + 1), "cv_mse": mse, "se": se, "se_vs_best": se_d})


def nested_georegimes(cells: pd.DataFrame, parent_col: str, x_cols, y_col: str, unit_col: str, select_p: bool = True,
                      p_max: int = 6, se_rule: str = "argmin", **kw) -> pd.DataFrame:
    """GeoRegime sub-regimes learned separately inside each region of a label-free parent partition.

    The number of sub-regimes per parent is chosen by `select_n_regimes` (select_p=True) or capped at p_max.
    Returns one row per (cell, parent): cx, cy, parent, region; sub-regime ids are unique across parents; the chosen p
    and the cross-validation tables are in `.attrs["p_selected"]` and `.attrs["cv"]`.
    """
    out, off, chosen, cv = [], 0, {}, []
    for par, d in cells.groupby(parent_col):
        if (d.groupby(["cx", "cy"])[y_col].transform("size") >= kw.get("min_rows_cell", 10)).sum() == 0:
            continue
        p = p_max
        if select_p:
            p, tab = select_n_regimes(d, x_cols, y_col, unit_col, p_max=p_max, se_rule=se_rule, **kw)
            cv.append(tab.assign(parent=par))
        chosen[par] = p
        r = georegime_partition(d, x_cols, y_col, unit_col, p_max=p, **kw)
        r["region"] = r.region.to_numpy() + off; r["parent"] = par
        off = int(r.region.max()) + 1
        out.append(r)
    res = pd.concat(out, ignore_index=True)
    res.attrs["p_selected"] = chosen
    res.attrs["cv"] = pd.concat(cv, ignore_index=True) if cv else None
    return res


def assign_nested(region_cells: pd.DataFrame, parent: np.ndarray, cx: np.ndarray, cy: np.ndarray,
                  max_dist: float | None = None) -> np.ndarray:
    """Sub-regime of every place, searched only among learned cells of its own parent region (else OUTSIDE)."""
    parent = np.asarray(parent, object)
    lab = np.full(len(parent), OUTSIDE, object)
    for par, rc in region_cells.groupby("parent"):
        m = parent == par
        if m.any():
            lab[m] = assign_nearest(rc, np.asarray(cx)[m], np.asarray(cy)[m], max_dist=max_dist)
    return lab


def _align_to_reference(ref: pd.DataFrame, boot: pd.DataFrame) -> dict:
    """Map bootstrap sub-regime ids to reference ids of the same parent by maximum cell overlap (Hungarian)."""
    from scipy.optimize import linear_sum_assignment
    m = ref.merge(boot, on=["cx", "cy", "parent"], suffixes=("_ref", "_b"))
    mapping = {}
    for _, d in m.groupby("parent"):
        ct = pd.crosstab(d.region_b, d.region_ref)
        rows, cols = linear_sum_assignment(-ct.to_numpy())
        mapping.update({ct.index[i]: ct.columns[j] for i, j in zip(rows, cols)})
        for i in ct.index.difference(list(mapping)):                    # extra bootstrap regimes: largest overlap
            mapping[i] = ct.columns[ct.loc[i].to_numpy().argmax()]
    return mapping


def bootstrap_membership(cells: pd.DataFrame, parent_col: str, x_cols, y_col: str, unit_col: str, ref: pd.DataFrame,
                         n_boot: int = 30, seed: int = 0, n_jobs: int = 8, **kw) -> pd.DataFrame:
    """Soft sub-regime memberships of the reference cells from an event bootstrap of the structure fold.

    Units (events) of the structure fold are resampled with replacement, `nested_georegimes` is refitted, labels are
    aligned to `ref`, and gamma_k(cell) = share of refits (in which the cell appears) that put the cell in sub-regime k.
    Unstable cells get spread-out memberships (cf. RobustGeoCP M3: retain every plausible component). Uses only the
    structure fold, so memberships stay independent of the calibration losses.
    Returns `ref` with one column g_<k> per sub-regime and `n_present`.
    """
    from joblib import Parallel, delayed
    groups = {u: idx for u, idx in cells.groupby(unit_col).indices.items()}
    units = np.array(list(groups))
    rng = np.random.default_rng(seed)
    draws = [rng.choice(units, size=len(units), replace=True) for _ in range(n_boot)]

    def fit(draw):
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            sub = cells.iloc[np.concatenate([groups[u] for u in draw])]
            return nested_georegimes(sub, parent_col, x_cols, y_col, unit_col, **kw)

    parts = Parallel(n_jobs=n_jobs)(delayed(fit)(d) for d in draws)
    ks = sorted(ref.region.unique())
    key = {(r.cx, r.cy, r.parent): i for i, r in enumerate(ref.itertuples())}
    counts = np.zeros((len(ref), len(ks))); present = np.zeros(len(ref))
    col = {k: j for j, k in enumerate(ks)}
    for part in parts:
        mp = _align_to_reference(ref, part)
        for r in part.itertuples():
            i = key.get((r.cx, r.cy, r.parent))
            if i is not None and r.region in mp:
                counts[i, col[mp[r.region]]] += 1; present[i] += 1
    out = ref.copy().reset_index(drop=True)
    gamma = np.where(present[:, None] > 0, counts / np.maximum(present[:, None], 1),
                     (out.region.to_numpy()[:, None] == np.array(ks)[None, :]).astype(float))   # never refitted: reference label
    for k in ks:
        out[f"g_{k}"] = gamma[:, col[k]]
    out["n_present"] = present.astype(int)
    return out
