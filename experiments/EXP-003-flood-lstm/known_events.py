"""EXP-003 check: do the floods of this case (observed flow >= the gauge's observed 2-year flow) coincide with documented
damaging floods? For seven well-documented floods 2011-2017, the basins whose gauge lies in a box around the affected
area, the share of them whose observed flow reaches the 2-year flow inside the event window, against the same share in
200 random windows of equal length (1998-2018, same basins; seed 0). Event windows and boxes are set by hand from the
dates and places of the named events (no impact data used).

Outputs (this folder): known_events.csv (one row per event), known_events_gauges.csv (one row per basin and event: peak
flow, 2-year flow, peak date, model 2-year flow).
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "src"))
import run as R

EVENTS = [("Hurricane Irene", "Vermont / eastern New York", "2011-08-27", "2011-09-01", 42.5, 45.0, -74.5, -71.5),
          ("Colorado Front Range flood", "Colorado", "2013-09-11", "2013-09-20", 39.5, 40.8, -105.8, -104.6),
          ("Southern Alberta flood", "Alberta (Bow / Elbow)", "2013-06-19", "2013-06-26", 49.0, 52.0, -116.5, -113.5),
          ("Memorial Day flood", "Central Texas (Blanco)", "2015-05-23", "2015-05-28", 29.3, 30.6, -98.8, -97.3),
          ("Hurricane Joaquin rains", "South Carolina", "2015-10-02", "2015-10-08", 32.5, 35.0, -82.0, -79.0),
          ("Louisiana flood", "Louisiana", "2016-08-11", "2016-08-20", 30.0, 31.6, -92.2, -90.0),
          ("Hurricane Harvey", "Houston, Texas", "2017-08-25", "2017-09-05", 28.5, 31.0, -97.5, -94.0)]


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet"); P["date"] = pd.to_datetime(P.date)
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    q2 = {}
    for gid, g in P.groupby("gauge_id"):
        q2[gid] = R.q2_of(g.reset_index(drop=True), np.asarray(R.water_year(g.date)))
    rng = np.random.default_rng(0)
    starts = rng.choice(pd.date_range("1998-10-01", "2018-09-30", freq="D"), 200)
    rows, gauges = [], []
    for name, place, a, b, la0, la1, lo0, lo1 in EVENTS:
        ids = B[B.gauge_lat.between(la0, la1) & B.gauge_lon.between(lo0, lo1)].gauge_id
        w = P[P.gauge_id.isin(ids) & P.date.between(a, b) & P.q_obs.notna()]
        pk = w.loc[w.groupby("gauge_id").q_obs.idxmax(), ["gauge_id", "date", "q_obs"]].set_index("gauge_id")
        pk["q2"] = [q2[g][0] for g in pk.index]; pk["q2pred"] = [q2[g][1] for g in pk.index]
        pk = pk[np.isfinite(pk.q2)]
        hit = pk.q_obs >= pk.q2
        L = (pd.Timestamp(b) - pd.Timestamp(a)).days + 1
        allp = P[P.gauge_id.isin(pk.index)]
        base = []
        for d0 in starts:
            ww = allp[allp.date.between(d0, d0 + pd.Timedelta(days=L - 1)) & allp.q_obs.notna()]
            if len(ww):
                m = ww.groupby("gauge_id").q_obs.max(); base.append((m >= m.index.map(lambda g: q2[g][0])).mean())
        rows.append(dict(event=name, place=place, start=a, end=b, basins_in_box=len(ids), basins_with_obs=len(pk),
                         flooded=int(hit.sum()), share_flooded=hit.mean(), random_window_share=float(np.mean(base))))
        gauges.append(pk.assign(event=name, peak_ratio=pk.q_obs / pk.q2).reset_index()
                      .merge(B[["gauge_id", "gauge_name", "gauge_lat", "gauge_lon", "area", "region"]], on="gauge_id"))
    E = pd.DataFrame(rows); G = pd.concat(gauges, ignore_index=True).rename(columns={"date": "peak_date", "q_obs": "peak_q_obs"})
    E.to_csv(HERE / "known_events.csv", index=False); G.to_csv(HERE / "known_events_gauges.csv", index=False)
    pd.set_option("display.width", 200)
    print(E.round(3).to_string(index=False))
    print(G.sort_values(["event", "peak_ratio"], ascending=[True, False]).groupby("event").head(3)
          [["event", "gauge_id", "gauge_name", "area", "peak_date", "peak_ratio", "region"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
