"""R6 X11: is the realised loss stable over the scored years? (exchangeability over time)

Per case and rule, from the case's units.csv: mean unit loss in the early and the late half of the decided units (split
at the median unit in time; for flood and wildfire this is the middle of the scored years), and the
slope of unit loss on year with region fixed effects (OLS on within-region demeaned values). p value: years permuted
within each region (2,000 draws), two-sided. Units without a loss (deferred, or a flood region-year without floods) are
left out. Earthquake: one unit per event, region = NSHM West / CEUS of the epicentre, year = decimal year of the event.

    python x11_time_trend.py [--pre]      (--pre: the flood units before R6 X1, to reproduce an independent check)
Output: x11_time_trend.csv
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CASES = (("Flood", "EXP-003-flood-lstm", 0.3, "region", "wy", {"RegimeCRC (HydroBASINS)": "GeoCRC", "Global CRC": "standard CRC"}),
         ("Wildfire", "EXP-004-fpa-fod", 0.25, "gacc", "FIRE_YEAR", {"RegimeCRC (GACC)": "GeoCRC", "Global CRC": "standard CRC"}),
         ("Earthquake", "EXP-001-earthquake-ipe", 0.1, "region", "year", {"RegimeCRC (NSHM)": "GeoCRC", "Global CRC": "standard CRC"}))


def slope(y, x, g):
    """Within-region OLS slope of y on x."""
    d = pd.DataFrame({"y": y, "x": x, "g": g})
    xc = d.x - d.groupby("g").x.transform("mean"); yc = d.y - d.groupby("g").y.transform("mean")
    return float((xc * yc).sum() / (xc ** 2).sum())


def perm_p(y, x, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); obs = slope(y, x, g)
    idx = [np.where(g == v)[0] for v in np.unique(g)]
    hits = 0
    for _ in range(n):
        xp = x.copy()
        for i in idx:
            xp[i] = x[i][rng.permutation(len(i))]
        hits += abs(slope(y, xp, g)) >= abs(obs) - 1e-15
    return obs, (hits + 1) / (n + 1)


def main(pre=False):
    rows = []
    for case, d, a, reg, tcol, rules in CASES:
        f = EXP / d / ("units_preR6.csv" if pre and case == "Flood" else "units.csv")
        U = pd.read_csv(f, dtype={reg: str})
        if case == "Earthquake":
            t = pd.to_datetime(U.time, utc=True, format="ISO8601")
            U["year"] = t.dt.year + (t.dt.dayofyear - 1) / 365.25
        for sch, name in rules.items():
            u = U[(U.scheme == sch) & np.isclose(U.alpha, a)].dropna(subset=["loss"])
            x, y, g = u[tcol].to_numpy(float), u.loss.to_numpy(float), u[reg].astype(str).to_numpy()
            mid = np.sort(x)[len(x) // 2 - 1]                              # halves of the decided units in time
            b, p = perm_p(y, x, g)
            rows.append(dict(case=case, rule=name, alpha=a, units=len(u), years=f"{int(np.floor(x.min()))}-{int(np.floor(x.max()))}",
                             early=y[x <= mid].mean(), late=y[x > mid].mean(), slope_per_year=b, p_perm=p))
    T = pd.DataFrame(rows)
    T.to_csv(HERE / ("x11_time_trend_preR6.csv" if pre else "x11_time_trend.csv"), index=False)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main("--pre" in sys.argv[1:])
