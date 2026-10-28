"""Per-event decision table for the earthquake figures (R2-EQ1, R2-EQ2): for every scored event (2007-2024) and the three
rules at alpha 0.1, the loss (share of felt-report boxes above the issued intensity), the decision-aligned miss (share
of boxes with CDI >= VI issued below VI), the radius and area issued MMI >= VI, and the people inside that circle
(GHS-POP 2020). Deferred events (GeoCRC lam = NaN) are kept with NaN decisions so they can be reported separately.

Rules: No calibration (Raw IPE, lam = 0), One national CRC (Global CRC), GeoCRC (RegimeCRC (NSHM)); thresholds read
from units.csv, nothing is recalibrated. Uses run.load / run.ipe / run.pop_profile.
Output: ../eq_event_decisions.csv

    python eq_extract.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parents[1] / "src"))
import run as R

ALPHA = 0.1
RULES = {"Raw IPE (current practice)": "No calibration", "Global CRC": "One national CRC", "RegimeCRC (NSHM)": "GeoCRC"}


def main():
    b = R.load()
    U = pd.read_csv(EXP / "units.csv")
    U = U[U.scheme.isin(RULES) & (np.isclose(U.alpha.fillna(-1), ALPHA) | U.alpha.isna())]
    d = np.linspace(0, 1500, 7501)
    rows = []
    for _, u in U.iterrows():
        e = b[b.event == u.event]
        lam = u.lam
        row = dict(event=u.event, time=u.time, region=u.region, mag=u.mag, place=u.place, ev_lon=u.ev_lon, ev_lat=u.ev_lat,
                   rule=RULES[u.scheme], lam=lam, n_past=u.n_past, loss=u.loss, n_boxes=len(e), n_vi=int((e.cdi >= 6).sum()))
        if np.isfinite(lam):
            issued = e.mmi_ipe + lam
            hi = e.cdi >= 6
            row["miss_vi"] = float((issued[hi] < 6).mean()) if hi.any() else np.nan
            v = R.ipe(np.full_like(d, u.mag), d, "California") + lam
            row["radius_vi_km"] = float(d[v >= 6].max()) if (v >= 6).any() else 0.0
        else:
            row["miss_vi"] = row["radius_vi_km"] = np.nan
        rows.append(row)
    T = pd.DataFrame(rows)
    T["area_vi_km2"] = np.pi * T.radius_vi_km ** 2
    pops = []
    for ev, g in T.groupby("event"):
        rmax = g.radius_vi_km.max()
        prof = R.pop_profile(g.ev_lon.iloc[0], g.ev_lat.iloc[0], rmax) if rmax > 0 else None
        for i, r in g.radius_vi_km.items():
            pops.append((i, np.nan if not np.isfinite(r) else (0.0 if r <= 0 else
                         float(prof[1][np.searchsorted(prof[0], r, side="right")]))))
    T["pop_vi"] = pd.Series(dict(pops))
    T.to_csv(EXP / "eq_event_decisions.csv", index=False)
    # summary: all events, and CEUS restricted to the events GeoCRC certifies (shared events)
    cert = set(T[(T.rule == "GeoCRC") & T.lam.notna()].event)
    for lab, m in (("all scored", T.event.notna()), ("GeoCRC-certified only", T.event.isin(cert))):
        s = T[m].groupby(["region", "rule"]).agg(events=("event", "nunique"), loss=("loss", "mean"), miss_vi=("miss_vi", "mean"),
                                                  area=("area_vi_km2", "mean"), pop=("pop_vi", "mean"))
        print(lab); print(s.round(3).to_string())
    dfr = T[(T.rule == "GeoCRC") & T.lam.isna()]
    print("deferred:", dfr[["event", "time", "place", "mag", "n_past"]].to_string(index=False))


if __name__ == "__main__":
    main()
