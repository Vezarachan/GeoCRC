"""R6 X2 (R5 B3): calibrate without the events of 2000-2006.

Scoring starts in 2007 because earlier events may overlap the IPE's fitting data, yet in the main run the events of
2000-2006 also calibrate the margins. Here only events from 2007 on calibrate, in both regions (the CEUS events were not
in the California fit, so restricting them too is only simpler); each region then defers until it has 9 such events.
Everything else is the main R1 design (run.r1_event_units): one unit per event by epicentre, alpha = 0.1, scored 2007-2024.

Report per region, for standard CRC and GeoCRC (and the other rules of the main run): loss over decided events, deferrals,
mean margin, VI miss and mean area issued MMI >= VI; the main run is printed alongside.

    python x2_calib2007.py
Outputs (this folder): x2_calib2007_units.csv, x2_calib2007_table.csv.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R
from regimecrc import above_alpha_test


def table(U, A, design):
    rows = []
    for (sch, a), u in U[U.alpha.notna()].groupby(["scheme", "alpha"], sort=False):
        t = above_alpha_test(u, "audit", a).set_index("audit")
        for reg in ("West", "CEUS"):
            d = u[u.region == reg]; acted = d.lam.notna()
            ar = A[(A.scheme == sch) & (A.alpha == a) & (A.region == reg)].iloc[0]
            rows.append(dict(design=design, scheme=sch, region=reg, events=len(d), deferred=int((~acted).sum()),
                             loss=d.loss[acted].mean(), p_t_holm=t.p_t_holm.get(reg, np.nan), margin=d.lam[acted].mean(),
                             first_decided=str(d.time[acted].min().date()) if acted.any() else "",
                             miss_vi=ar.miss_cdi6, area6_mean_km2=ar.area6_mean_km2))
    return pd.DataFrame(rows)


def main():
    b = R.load()
    U0, b0, p0 = R.r1_event_units(b, R.ALPHAS_R1)
    U1, b1, p1 = R.r1_event_units(b, R.ALPHAS_R1, calib_from=R.SCORE_FROM)
    A0 = R.decision_and_area(U0, b0, p0, out=R.AUX.parent / "logs" / "x2_main_certified_events.csv")
    A1 = R.decision_and_area(U1, b1, p1, out="x2_calib2007_certified_events.csv")
    U1.to_csv(HERE / "x2_calib2007_units.csv", index=False)
    T = pd.concat([table(U0, A0, "main: calibrate from 2000"), table(U1, A1, "X2: calibrate from 2007")], ignore_index=True)
    T.to_csv(HERE / "x2_calib2007_table.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
