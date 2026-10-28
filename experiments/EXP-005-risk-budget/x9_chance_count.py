"""R6 X9 (R2 FG4): how many regions sit above alpha by point estimate when every region meets alpha exactly?

GeoCRC unit losses of each region are shifted so that the region's mean is exactly alpha (a null in which every region
keeps its promise, with its own year-to-year spread). Years are then resampled with replacement, jointly for all regions
(so shared year shocks stay), and the regions whose resampled mean exceeds alpha are counted. Units without a loss are
left out, as in the main audit. Flood: 17 regions, 10-12 region-years with floods each, alpha 0.3 (after R6 X1);
wildfire: 9 GACCs, 10 GACC-years each, alpha 0.25. The observed count is printed alongside.

    python x9_chance_count.py
Output: x9_chance_count.csv
"""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CASES = (("Flood", "EXP-003-flood-lstm", "RegimeCRC (HydroBASINS)", 0.3, "region", "wy"),
         ("Wildfire", "EXP-004-fpa-fod", "RegimeCRC (GACC)", 0.25, "gacc", "FIRE_YEAR"))
N_BOOT = 10_000


def main():
    rng = np.random.default_rng(0)
    rows = []
    for case, d, sch, a, reg, tcol in CASES:
        U = pd.read_csv(EXP / d / "units.csv", dtype={reg: str})
        u = U[(U.scheme == sch) & np.isclose(U.alpha, a)].dropna(subset=["loss"])
        piv = u.pivot_table(index=tcol, columns=reg, values="loss")                 # years x regions (NaN = no loss)
        V = piv.to_numpy(float); ok = np.isfinite(V)
        obs = int((np.nanmean(V, 0) > a).sum())
        V0 = np.where(ok, V - np.nanmean(V, 0) + a, 0.0)                           # every region's mean = alpha
        draws = rng.integers(0, len(piv), (N_BOOT, len(piv)))
        num, den = V0[draws].sum(1), ok[draws].sum(1)
        m = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        cnt = (m > a + 1e-12).sum(1)
        n = ok.sum(0)
        rows.append(dict(case=case, rule="GeoCRC", alpha=a, regions=V.shape[1], units_per_region=f"{n.min()}-{n.max()}",
                         observed_above=obs, null_median=float(np.median(cnt)), null_q05=float(np.quantile(cnt, 0.05)),
                         null_q95=float(np.quantile(cnt, 0.95)), p_at_least_observed=float((cnt >= obs).mean())))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / "x9_chance_count.csv", index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    main()
