"""Audit of realised losses: per audit region, with deferral reported explicitly.

R1 additions (C5, C7): unit status (certified / non-informative / deferred), the effective target of CRC, a weighted
summary that aggregates to one value per (region, time unit) and bootstraps time units jointly across regions (shared year
shocks), and a paired comparison of two rules on identical units with Holm adjustment across regions.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

STATUS = ("certified", "non_informative", "deferred")


def boot_ci(x, n: int = 4000, seed: int = 0, level: float = 0.95):
    """Unit-bootstrap interval of the mean (units are the exchangeable objects, e.g. events)."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    m = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    a = (1 - level) / 2
    return float(np.quantile(m, a)), float(np.quantile(m, 1 - a))


def effective_target(alpha: float, n, B: float = 1.0):
    """Mean past loss that CRC must reach with n past units: (alpha (n + 1) - B) / n (negative = infeasible)."""
    n = np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, (alpha * (n + 1) - B) / n, np.nan)


def unit_status(lam, grid_end: float, tol: float = 0.0) -> np.ndarray:
    """certified (finite threshold inside the grid), non_informative (the end of the grid: always alert, flag every fire,
    largest margin) or deferred (NaN). Thresholds are grid values, so the end is matched exactly (tol = 0, CODE-2: the
    default np.isclose tolerance labelled a certified 0.99999 on the fire grid as the end 1.0)."""
    lam = np.asarray(lam, float)
    end = np.isfinite(lam) & (np.abs(np.nan_to_num(lam, nan=np.inf) - grid_end) <= tol)
    return np.where(~np.isfinite(lam), "deferred", np.where(end, "non_informative", "certified"))


def summarise(df: pd.DataFrame, by: str, loss: str, lam: str, alpha: float, severe: float = 0.2, status: str = None) -> pd.DataFrame:
    """Per group: units scored, deferred, mean loss with interval, share of units with loss > severe, mean threshold.
    With `status` (a column from unit_status), also the shares of certified, non-informative and deferred units.
    Units that acted but have no loss (NaN, e.g. a region-year without floods, R6 X1) count in `units` and in the status
    shares but not in the loss statistics."""
    rows = []
    for g, d in df.groupby(by):
        acted = d[lam].notna()
        x = d.loc[acted, loss].dropna()
        lo, hi = boot_ci(x)
        row = {by: g, "units": len(d), "deferred": int((~acted).sum()), "mean_loss": x.mean(), "ci_lo": lo, "ci_hi": hi,
               f"share_loss_gt_{severe}": float(np.mean(x > severe)) if len(x) else np.nan,
               "mean_threshold": d.loc[acted, lam].mean(), "meets_alpha": bool(x.mean() <= alpha) if len(x) else None}
        if status is not None:
            for s_ in STATUS:
                row[f"share_{s_}"] = float((d[status] == s_).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def _per_time(df, by, time_col, loss, weight_col):
    """One value per (region, time unit): weighted mean of the scored pieces (NaN loss = deferred piece, left out)."""
    d = df[[by, time_col, loss] + ([weight_col] if weight_col else [])].copy()
    d["_w"] = d[weight_col].astype(float) if weight_col else 1.0
    ok = d[loss].notna() & (d._w > 0)
    d["_wl"] = np.where(ok, d[loss].fillna(0) * d._w, 0.0); d["_ww"] = np.where(ok, d._w, 0.0)
    a = d.groupby([by, time_col]).agg(wl=("_wl", "sum"), ww=("_ww", "sum")).reset_index()
    a["value"] = np.where(a.ww > 0, a.wl / a.ww.where(a.ww > 0, 1), np.nan)
    return a[[by, time_col, "value"]]


def summarise_weighted(df: pd.DataFrame, by: str, time_col: str, loss: str = "loss", weight_col: str = None,
                       n_boot: int = 4000, seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Per region: mean over time units of the weighted per-time-unit loss, with a cluster bootstrap that resamples time
    units jointly for all regions (so shared year shocks stay in the interval). A time unit whose pieces are all deferred
    is counted in `deferred` and left out of the mean. The last row (`by` = "ALL", CODE-3) pools all (region, time unit)
    values with equal weight and uses the same time-unit draws."""
    a = _per_time(df, by, time_col, loss, weight_col)
    times = np.sort(a[time_col].unique())
    piv = a.pivot(index=time_col, columns=by, values="value").reindex(times)
    present = df.groupby([by, time_col]).size().unstack(by).reindex(times).notna()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(times), (n_boot, len(times)))
    q = (1 - level) / 2

    def row(g, v, ok, n_present):
        vv = np.where(ok, v, 0.0)
        num, den = vv[draws].sum(1), ok[draws].sum(1)
        if v.ndim == 2:                                          # pooled: (time, region) -> sums over regions per draw
            num, den = num.sum(1), den.sum(1)
        bm = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        return {by: g, "time_units": int(n_present), "deferred": int(n_present - ok.sum()),
                "mean_loss": float(v[ok].mean()) if ok.any() else np.nan,
                "ci_lo": float(np.nanquantile(bm, q)) if ok.sum() > 1 else np.nan,
                "ci_hi": float(np.nanquantile(bm, 1 - q)) if ok.sum() > 1 else np.nan}

    V = piv.to_numpy(float); OK = np.isfinite(V)
    rows = [row(g, V[:, j], OK[:, j], present[g].sum()) for j, g in enumerate(piv.columns)]
    rows.append(row("ALL", V, OK & present[piv.columns].to_numpy(), present[piv.columns].to_numpy().sum()))
    return pd.DataFrame(rows)


def holm(p) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN entries are left out and returned as NaN)."""
    p = np.asarray(p, float); out = np.full(len(p), np.nan); ok = np.isfinite(p)
    idx = np.where(ok)[0]; m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx])]
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out[order] = np.minimum(adj, 1.0)
    return out


def paired_test(df_a: pd.DataFrame, df_b: pd.DataFrame, by: str, time_col: str, loss: str = "loss",
                n_boot: int = 4000, seed: int = 0, level: float = 0.95) -> pd.DataFrame:
    """Rule A minus rule B per region, on identical (region, time) units where both rules acted.

    Per region: number of paired units, mean difference with a bootstrap percentile interval (time units resampled),
    a one-sided Wilcoxon signed-rank p and a one-sided t p for 'A has the larger loss', and Holm-adjusted versions of
    both across regions."""
    from scipy import stats
    m = df_a[[by, time_col, loss]].merge(df_b[[by, time_col, loss]], on=[by, time_col], suffixes=("_a", "_b"))
    m = m[m[f"{loss}_a"].notna() & m[f"{loss}_b"].notna()]
    rng = np.random.default_rng(seed); q = (1 - level) / 2
    rows = []
    for g, d in m.groupby(by):
        x = (d[f"{loss}_a"] - d[f"{loss}_b"]).to_numpy(float)
        row = {by: g, "n_paired": len(x), "mean_a": d[f"{loss}_a"].mean(), "mean_b": d[f"{loss}_b"].mean(), "diff": x.mean()}
        if len(x) > 1:
            bm = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
            row["diff_lo"], row["diff_hi"] = float(np.quantile(bm, q)), float(np.quantile(bm, 1 - q))
            nz = x[x != 0]
            row["p_wilcoxon"] = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
            sd = x.std(ddof=1)
            row["p_t"] = float(stats.t.sf(x.mean() / (sd / np.sqrt(len(x))), len(x) - 1)) if sd > 0 else (0.0 if x.mean() > 0 else 1.0)
        else:
            row.update(diff_lo=np.nan, diff_hi=np.nan, p_wilcoxon=np.nan, p_t=np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_wilcoxon_holm"] = holm(out.p_wilcoxon); out["p_t_holm"] = holm(out.p_t)
    return out


def above_alpha_test(df: pd.DataFrame, by: str, alpha: float, loss: str = "loss") -> pd.DataFrame:
    """Per region: one-sided tests that the mean loss over scored units exceeds alpha (t test and Wilcoxon signed-rank
    on loss - alpha), with Holm adjustment across regions. The same standard is applied to every rule."""
    from scipy import stats
    rows = []
    for g, d in df.groupby(by):
        x = d[loss].dropna().to_numpy(float) - alpha
        row = {by: g, "n": len(x), "mean_loss": x.mean() + alpha if len(x) else np.nan}
        if len(x) > 1:
            sd = x.std(ddof=1)
            row["p_t"] = float(stats.t.sf(x.mean() / (sd / np.sqrt(len(x))), len(x) - 1)) if sd > 0 else (0.0 if x.mean() > 0 else 1.0)
            nz = x[x != 0]
            row["p_wilcoxon"] = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
        else:
            row.update(p_t=np.nan, p_wilcoxon=np.nan)
        rows.append(row)
    out = pd.DataFrame(rows)
    if len(out):
        out["p_t_holm"] = holm(out.p_t); out["p_wilcoxon_holm"] = holm(out.p_wilcoxon)
    return out


def between_region_test(df: pd.DataFrame, by: str, time_col: str, loss: str = "loss", n_perm: int = 4999,
                        seed: int = 0) -> dict:
    """R2-S3 headline test: is the loss spread between regions larger than chance? Statistic = SD of the region means of
    the unit losses; null = region labels permuted within each time unit (keeps shared year/event shocks). Units without
    a loss (deferred) are dropped. Returns the observed SD and the one-sided permutation p-value."""
    d = df[[by, time_col, loss]].dropna()
    lab, t, x = d[by].to_numpy(), d[time_col].to_numpy(), d[loss].to_numpy(float)
    codes, lab_i = np.unique(lab, return_inverse=True)

    def stat(li):
        s = np.bincount(li, x, len(codes)); n = np.bincount(li, minlength=len(codes))
        m = s[n > 0] / n[n > 0]
        return m.std(ddof=1) if len(m) > 1 else np.nan

    obs = stat(lab_i)
    rng = np.random.default_rng(seed)
    groups = [np.where(t == v)[0] for v in np.unique(t)]
    hits = 0
    for _ in range(n_perm):
        perm = lab_i.copy()
        for g in groups:
            perm[g] = lab_i[g][rng.permutation(len(g))]
        hits += stat(perm) >= obs - 1e-12
    return {"sd_between": float(obs), "p_perm": (hits + 1) / (n_perm + 1)}
