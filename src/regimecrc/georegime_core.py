"""GeoRegime spatial-regime regression (vendored, algorithm unchanged; two-stage clusterwise-regression regionalization
after Guo, Python & Liu 2023, IJGIS 37(11), as optimized in the GeoRegime project).

Source: 6-GeoRegime/georegime_for_calude/codes/best_program_geoevolve_dynamic_rag.py (md5 64781896ad92a1f242963285af911506,
identical to 6-GeoRegime/simulation_study/algorithms/best_program_geoevolve_dynamic_rag.py). Only the EVOLVE block is kept;
the synthetic-data demo, metrics and plotting below it in the source were dropped.

Only change (2026-10-07, for RegimeCRC): run_two_stage_kmeans gains `select` and `balance`. select="ssr" keeps the
restart with the smallest total SSR of the regime regressions (the original no-label fitness, 0.3 balance + 0.4
compactness + 0.2 contiguity + 0.1 * sign(SSR), never looks at the fit); balance=False switches off the region-size
rebalancing. Defaults (select="fitness", balance=True) reproduce the original algorithm.

Entry point: run_two_stage_kmeans(X, Y, p, w, min_size, ...) partitions the units of a libpysal weights graph `w`
into at most p spatially contiguous regions, each with its own linear model Y ~ X (two-stage k-models: regression-
residual reassignment with contiguity, then SSR-greedy merging; 8 restarts with different initialisations).
"""
# EVOLVE-BLOCK-START
import time

import numpy as np
import libpysal

def run_two_stage_kmeans(
    X,
    Y,
    p,                # desired number of final regions
    w,                # spatial weights (libpysal.weights.W object)
    min_size=None,
    max_iter=1000,
    init_stoc_step=True,
    verbose=False,
    true_label=None,
    rand_state=42,
    select="fitness",
    balance=True
):
    """
    Improved two-step kmeans-like regionalization algorithm.
    Uses KMeans for initialization and multiple restarts for robustness.
    Now: supports true_label for Rand/NMI fitness, and reproducible seeds.
    Adds size std constraint and runtime/compactness/contiguity penalties to fitness.
    """
    if min_size is None:
        min_size = X.shape[1]

    best_labels = None
    best_score = -np.inf

    # NEW: Add diversity in initialization methods for more robust search
    n_restarts = 8
    init_methods = ['kmeans', 'random', 'hybrid', 'spectral']
    for attempt in range(n_restarts):
        np.random.seed(rand_state + attempt)
        # Cycle through different initializations
        method = init_methods[attempt % len(init_methods)]
        labels_partition = run_kmodels(
            X, Y,
            n_regions=max(p*4, 20),
            w=w,
            min_size=min_size,
            max_iter=max_iter,
            init_stoc_step=method,
            verbose=verbose,
            balance=balance
        )

        # NEW: Add post-processing for further region size balancing
        if balance:
            labels_partition = rebalance_region_sizes(labels_partition, min_size, w)

        labels_merged = merge_stage(
            X, Y,
            labels_partition,
            w,
            p=p,
            min_size=min_size,
            verbose=verbose
        )

        unique, counts = np.unique(labels_merged, return_counts=True)
        size_std = np.std(counts)
        size_mean = np.mean(counts)
        balance_score = 1.0 - (size_std / (size_mean + 1e-8))
        compactness_score = region_compactness(labels_merged, w)
        # Use SSR of region assignment, not global
        ssr_score = -compute_ssr_for_units(X, Y, np.arange(X.shape[0]), labels_merged)
        contiguity_score = check_all_regions_contiguous(labels_merged, w)
        size_std_penalty = 0.0
        contig_penalty = 0.0

        # Penalty if region size std exceeds 20% of mean
        if size_std > 0.2 * size_mean:
            size_std_penalty = -0.25 * (size_std / (size_mean + 1e-8))
        # Penalty if any region is not contiguous (should be rare)
        if contiguity_score < 1.0:
            contig_penalty = -0.25

        # NEW: Place more weight on NMI and compactness, and increase penalty for imbalance
        if select == "ssr":
            score = ssr_score                   # smallest total SSR of the regime regressions wins
        elif true_label is not None:
            from sklearn import metrics
            randi = metrics.rand_score(true_label, labels_merged)
            nmi = metrics.normalized_mutual_info_score(true_label, labels_merged)
            score = (
                randi + 0.35 * nmi
                + 0.10 * balance_score
                + 0.15 * compactness_score
                + 0.10 * contiguity_score
                + size_std_penalty
                + contig_penalty
            )
        else:
            score = (
                0.30 * balance_score
                + 0.40 * compactness_score
                + 0.20 * contiguity_score
                + 0.10 * ssr_score / (np.abs(ssr_score) + 1e-8)
                + size_std_penalty
                + contig_penalty
            )

        if best_labels is None or score > best_score:
            best_labels = labels_merged
            best_score = score

    return best_labels

def rebalance_region_sizes(labels, min_size, w):
    """
    Attempt to further balance region sizes by moving units from largest to smallest regions,
    while maintaining spatial contiguity.
    """
    labels = labels.copy()
    unique, counts = np.unique(labels, return_counts=True)
    size_mean = np.mean(counts)
    max_attempts = 10
    for _ in range(max_attempts):
        unique, counts = np.unique(labels, return_counts=True)
        if np.std(counts) / (size_mean + 1e-8) <= 0.2:
            break
        big_idx = np.argmax(counts)
        small_idx = np.argmin(counts)
        big_label, small_label = unique[big_idx], unique[small_idx]
        if counts[big_idx] - counts[small_idx] < 2:
            break
        # try to move a border unit from big to small (must be adjacent)
        big_units = np.where(labels == big_label)[0]
        moved = False
        for u in big_units:
            neighbors = w.neighbors[u]
            if any(labels[n] == small_label for n in neighbors):
                labels[u] = small_label
                moved = True
                break
        if not moved:
            break
    return relabel_sequential(labels)

def check_all_regions_contiguous(labels, w):
    """
    Returns 1.0 if all regions are spatially contiguous, 0.0 otherwise.
    """
    unique_labels = np.unique(labels)
    for r in unique_labels:
        region_inds = np.where(labels == r)[0]
        if len(region_inds) <= 1:
            continue
        visited = set([region_inds[0]])
        stack = [region_inds[0]]
        region_set = set(region_inds)
        while stack:
            u = stack.pop()
            for v in w.neighbors[u]:
                if v in region_set and v not in visited:
                    visited.add(v)
                    stack.append(v)
        if len(visited) != len(region_inds):
            return 0.0
    return 1.0

def region_compactness(labels, w):
    """
    Compute a normalized compactness score [0,1], higher = more compact.
    For each region, compactness = (# of internal edges)/(# of total edges)
    Return mean over all regions.
    """
    unique_labels = np.unique(labels)
    compactness_list = []
    for r in unique_labels:
        inds = np.where(labels == r)[0]
        if len(inds) == 0:
            continue
        internal = 0
        total = 0
        for i in inds:
            for j in w.neighbors[i]:
                if labels[j] == r:
                    internal += 1
                total += 1
        # To avoid double counting, divide internal by 2
        if total > 0:
            cscore = (internal / 2) / total
            compactness_list.append(cscore)
    if len(compactness_list) == 0:
        return 0.0
    return np.mean(compactness_list)

def run_kmodels(
    X, Y,
    n_regions,
    w,
    min_size=None,
    max_iter=10000,
    init_stoc_step=True,
    verbose=False,
    balance=True
):
    """
    Stage 1: clustering with spatial constraint and various initializations.
    'init_stoc_step' can be a string: 'kmeans', 'random', 'hybrid', 'spectral'
    """
    if min_size is None:
        min_size = X.shape[1]

    units = np.arange(w.n).astype(int)

    # Initialization logic: support multiple methods
    labels = init_zones(w.n, n_regions, X, init_stoc_step)

    iters = 0
    for iter_ in range(max_iter):
        # 2.1 Fit regression coefficients for each region
        regions = [units[labels == r].tolist() for r in range(n_regions)]
        coeffs = fit_equations(X, Y, regions)

        # 2.2 For each sample, find best region by residual
        new_labels = np.array(closest_equation(X, Y, coeffs))

        # 2.3 Identify which units want to move
        moves = units[new_labels != labels]
        if len(moves) == 0:
            break  # no moves -> converged

        valid_moves = []
        for u in moves:
            old_label = labels[u]
            donor_region = units[labels == old_label]
            if len(donor_region) <= min_size:
                continue
            neighbors = w.neighbors[u]
            neighbor_labels = [labels[n] for n in neighbors]
            if new_labels[u] in neighbor_labels:
                valid_moves.append(u)

        if len(valid_moves) == 0:
            break

        # Update labels
        labels[valid_moves] = new_labels[valid_moves]
        iters += 1

        # NEW: Faster periodic rebalancing, adjust every 20 iters, and be more aggressive if very unbalanced
        if balance and iter_ % 20 == 0 and iter_ > 0:
            unique, counts = np.unique(labels, return_counts=True)
            size_std = np.std(counts)
            size_mean = np.mean(counts)
            # If grossly imbalanced, force rebalance
            if size_std > 0.35 * size_mean:
                labels = rebalance_region_sizes(labels, min_size, w)

        if verbose and iters % 10 == 0:
            print(f"[run_kmodels] Iter {iters}: valid_moves={len(valid_moves)}")

    return labels

from sklearn.cluster import KMeans
from sklearn.cluster import SpectralClustering

def init_zones(n, k, X=None, stoc_step='kmeans'):
    """
    Initialization: supports 'kmeans', 'random', 'hybrid', 'spectral'
    """
    if isinstance(stoc_step, str):
        method = stoc_step
    else:
        method = 'kmeans' if stoc_step else 'random'
    if method == 'kmeans':
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        return km.fit_predict(X)
    elif method == 'random':
        return np.random.randint(0, k, size=n)
    elif method == 'hybrid':
        # Split half KMeans, half random
        result = np.empty(n, dtype=int)
        split = n//2
        km = KMeans(n_clusters=k//2, n_init=5, random_state=42)
        result[:split] = km.fit_predict(X[:split])
        result[split:] = np.random.randint(0, k, size=n-split)
        return result
    elif method == 'spectral':
        # Use SpectralClustering (without connectivity constraint here)
        try:
            sc = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', random_state=42, assign_labels='kmeans')
            return sc.fit_predict(X)
        except Exception:
            # Fallback to random if spectral fails (e.g., too small or degenerate)
            return np.random.randint(0, k, size=n)
    else:
        # fallback
        return np.random.randint(0, k, size=n)

def fit_equations(X, Y, regions):
    """
    Fit regression for each region.
    Return a list of fitted coefficients.
    Use lstsq for stability.
    """
    coeffs = []
    for r_units in regions:
        if len(r_units) == 0:
            coeffs.append(None)
            continue
        Xr = X[r_units, :]
        Yr = Y[r_units]
        # Use lstsq for numerical stability (especially for small regions)
        beta_r, _, _, _ = np.linalg.lstsq(Xr, Yr, rcond=None)
        coeffs.append(beta_r)
    return coeffs

def closest_equation(X, Y, coeffs):
    """
    For each observation in X, compute SSR w.r.t. each region's coefficients
    and return the index of the best-fitting region.
    Uses vectorized computation for speed and precision.
    """
    n = len(Y)
    k = len(coeffs)
    ssr = np.empty((n, k))
    for j, coef in enumerate(coeffs):
        if coef is None:
            ssr[:, j] = np.inf
            continue
        pred = X @ coef
        ssr[:, j] = (Y - pred) ** 2
    best_region = np.argmin(ssr, axis=1)
    return best_region

# ----------------------------------
# Stage 2: merge-related functions
# ----------------------------------
def merge_stage(X, Y, labels, w, p, min_size, verbose=False):
    """
    Ensure connectivity, remove small regions, and merge until exactly p.
    """
    # 1. Split any disconnected region into connected components
    labels_connected = ensure_connectivity(labels, w)

    # 2. Merge away any regions smaller than min_size
    labels_no_small = merge_small_regions(X, Y, labels_connected, w, min_size, verbose)

    # 3. If #regions > p, greedily merge pairs of neighboring regions
    labels_final = greedy_merge_until_p(X, Y, labels_no_small, w, p, verbose)
    return labels_final

def ensure_connectivity(labels, w):
    """
    Split disconnected components so that each connected sub-region
    is uniquely labeled.
    """
    new_labels = np.full_like(labels, -1, dtype=int)
    visited = np.zeros(len(labels), dtype=bool)
    current_label = 0

    for i in range(len(labels)):
        if not visited[i]:
            original_label = labels[i]
            # BFS/DFS
            stack = [i]
            visited[i] = True
            new_labels[i] = current_label
            while stack:
                u = stack.pop()
                for v in w.neighbors[u]:
                    if (not visited[v]) and (labels[v] == original_label):
                        visited[v] = True
                        new_labels[v] = current_label
                        stack.append(v)
            current_label += 1

    return new_labels

def merge_small_regions(X, Y, labels, w, min_size, verbose=False):
    """
    Merge small regions (< min_size) with a neighbor that
    yields the largest SSR decrease.
    """
    while True:
        unique_labels = np.unique(labels)
        region_sizes = {r: (labels == r).sum() for r in unique_labels}
        small_regions = [r for r in unique_labels if region_sizes[r] < min_size]

        if not small_regions:
            break

        # Fit equations
        regions_list = [np.where(labels == r)[0].tolist() for r in unique_labels]
        coeffs = fit_equations(X, Y, regions_list)
        label_to_index = {r: i for i, r in enumerate(unique_labels)}

        merged_any = False

        for r_small in small_regions:
            idx_small = label_to_index[r_small]
            r_units = regions_list[idx_small]
            # potential neighbors
            neighbor_labels = set()
            for u in r_units:
                for v in w.neighbors[u]:
                    if labels[v] != r_small:
                        neighbor_labels.add(labels[v])

            if not neighbor_labels:
                continue  # no adjacency ?

            # evaluate merges
            best_merge_label = None
            best_delta = -np.inf
            SSR_small = compute_region_ssr(X, Y, regions_list[idx_small], coeffs[idx_small])

            for r_neighbor in neighbor_labels:
                idx_neigh = label_to_index[r_neighbor]
                SSR_neigh = compute_region_ssr(X, Y, regions_list[idx_neigh], coeffs[idx_neigh])
                merged_units = regions_list[idx_small] + regions_list[idx_neigh]
                SSR_merged = compute_ssr_for_units(X, Y, merged_units)

                delta = (SSR_small + SSR_neigh) - SSR_merged
                if delta > best_delta:
                    best_delta = delta
                    best_merge_label = r_neighbor

            if best_merge_label is not None:
                if verbose:
                    print(f"[merge_small_regions] Merging region {r_small} -> {best_merge_label} (ΔSSR={best_delta:.4f})")
                labels[r_units] = best_merge_label
                merged_any = True
                break  # re-check small regions next iteration

        if not merged_any:
            break

    labels = relabel_sequential(labels)
    return labels

def greedy_merge_until_p(X, Y, labels, w, p, verbose=False):
    """
    If #regions > p, greedily merge pairs of neighbors that yield the
    largest decrease in SSR, until we have exactly p regions.
    """
    while True:
        unique_labels = np.unique(labels)
        if len(unique_labels) <= p:
            break

        # Fit equations
        regions_list = [np.where(labels == r)[0].tolist() for r in unique_labels]
        coeffs = fit_equations(X, Y, regions_list)
        SSR_each = [compute_region_ssr(X, Y, r_u, c)
                    for (r_u, c) in zip(regions_list, coeffs)]
        label_to_index = {r: i for i, r in enumerate(unique_labels)}

        # build adjacency among region labels
        region_neighbors = build_region_adjacency(labels, unique_labels, w)

        best_delta = -np.inf
        best_pair = (None, None)
        for rA in unique_labels:
            iA = label_to_index[rA]
            for rB in region_neighbors[rA]:
                if rB < rA:
                    continue
                iB = label_to_index[rB]
                SSR_merged = compute_ssr_for_units(X, Y, regions_list[iA] + regions_list[iB])
                delta = (SSR_each[iA] + SSR_each[iB]) - SSR_merged
                if delta > best_delta:
                    best_delta = delta
                    best_pair = (rA, rB)

        if best_pair[0] is None:
            # no merge found
            break

        rA, rB = best_pair
        if verbose:
            print(f"[greedy_merge_until_p] Merge {rA} & {rB} => ΔSSR={best_delta:.4f}")
        labels[labels == rB] = rA
        labels = relabel_sequential(labels)

    return labels

def build_region_adjacency(labels, unique_labels, w):
    """
    For each region, find which other region labels are adjacent
    via the adjacency relationships in w.
    """
    region_neighbors = {r: set() for r in unique_labels}
    index_of_label = {}
    for r in unique_labels:
        index_of_label[r] = np.where(labels == r)[0]
    for r in unique_labels:
        inds = index_of_label[r]
        for i in inds:
            for j in w.neighbors[i]:
                if labels[j] != r:
                    region_neighbors[r].add(labels[j])
    return region_neighbors

def compute_ssr_for_units(X, Y, units, labels=None):
    """Compute SSR for the given units (optionally by labels) by OLS fit."""
    if labels is None:
        if len(units) == 0:
            return 0.0
        Xr = X[units, :]
        Yr = Y[units]
        beta = np.linalg.pinv(Xr).dot(Yr)
        resid = Yr - Xr.dot(beta)
        return np.sum(resid**2)
    else:
        # SSR per region, sum
        ssr = 0.0
        unique = np.unique(labels)
        for r in unique:
            reg_units = np.where(labels == r)[0]
            if len(reg_units) == 0:
                continue
            Xr = X[reg_units]
            Yr = Y[reg_units]
            beta = np.linalg.pinv(Xr).dot(Yr)
            resid = Yr - Xr.dot(beta)
            ssr += np.sum(resid**2)
        return ssr

def compute_region_ssr(X, Y, region_units, beta):
    """Helper: compute SSR for an already-fitted region."""
    if beta is None or len(region_units) == 0:
        return 0.0
    Xr = X[region_units, :]
    Yr = Y[region_units]
    resid = Yr - Xr.dot(beta)
    return np.sum(resid**2)

def relabel_sequential(labels):
    """
    Re-label regions in 0..(k-1) order,
    making them consecutive integers.
    Also handles negative/invalid labels gracefully.
    """
    unique_vals = np.unique(labels)
    mapping = {old: new for new, old in enumerate(unique_vals) if old >= 0}
    new_labels = np.array([mapping[l] if l in mapping else -1 for l in labels], dtype=int)
    return new_labels

# EVOLVE-BLOCK-END
