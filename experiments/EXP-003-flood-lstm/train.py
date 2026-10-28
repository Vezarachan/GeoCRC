"""EXP-003 predictor: an LSTM streamflow forecast model (Kratzert et al. 2019 type, with observed-flow inputs as in
Nearing et al. 2022) trained on Caravan US and Canadian basins, water years 1982-1997.

Basins: US and Canadian gauges of the Caravan 'camels' and 'hysets' subsets (a HYSETS gauge that is also a CAMELS gauge is
kept once, from CAMELS), 50-5,000 km2, degree of regulation < 10% (HydroATLAS dor_pc_pva), >= 80% streamflow coverage in
water years 1982-1997 and >= 60% in the evaluation years up to a last observation after 2008-09-30. Region = HydroBASINS
v1c level-3 polygon (Lehner & Grill 2013) containing the gauge; at most --max-per-region basins per region (random, fixed
seed); regions with fewer than --min-per-region eligible basins are left out.
Forecast setting: on issue day t (end of day) the model sees, for days up to t only, 10 ERA5-Land daily variables (a
stand-in for a near-real-time weather analysis; no weather forecast is used), the observed streamflow and a flag for
missing observations, plus static Caravan/HydroATLAS attributes. Target: the highest daily flow of days t+1 ... t+LEAD
(mm/day), LEAD = 3. Gauges report in real time, so the observed flow up to t is available at decision time.
Training: 365-day sequences ending on issue days of water years 1982-1997 whose target window is observed and ends within
the training period, NSE* loss (squared error weighted by 1 / (basin std + 0.1)^2, Kratzert et al. 2019), Adam, fixed
number of epochs (nothing after the training end is used). The flow input of a quarter of the training sequences is
withheld over a random final stretch, so that the model also forecasts across gauge outages (Nearing et al. 2022).
Prediction: 730-day windows with stride 365; the last 365 outputs are kept, so every day has >= 365 days of warm-up.
Outputs (data root caravan/): basins.csv, lstm.pt, pred.parquet (gauge_id, date = issue day t, q_obs = observed flow on
t, y_obs = observed highest flow of t+1 ... t+LEAD, q_pred = its forecast, for 1981-2018).

    python train.py [--epochs 30] [--max-per-region 150] [--min-per-region 10] [--dev]
    python train.py --basins basins.csv --train-end 1993-09-30 --tag _s93     # structure-fold model for GeoRegime
The structure-fold model (same basins, trained on water years 1982-1993) gives out-of-time predictions for 1994-1997,
which GeoRegime uses to learn regimes without touching the calibration years (1998 on).
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
import torch, torch.nn as nn
from shapely.geometry import shape, Point
from shapely.strtree import STRtree

DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))) / "caravan"
CAR = DATA / "Caravan-nc"
DYN = ["total_precipitation_sum", "potential_evaporation_sum_FAO_PENMAN_MONTEITH", "temperature_2m_mean",
       "temperature_2m_min", "temperature_2m_max", "surface_net_solar_radiation_mean", "surface_net_thermal_radiation_mean",
       "surface_pressure_mean", "dewpoint_temperature_2m_mean", "snow_depth_water_equivalent_mean"]
STAT = ["p_mean", "pet_mean_FAO_PM", "aridity_FAO_PM", "frac_snow", "high_prec_freq", "high_prec_dur", "low_prec_freq",
        "seasonality_FAO_PM", "ele_mt_sav", "slp_dg_sav", "for_pc_sse", "cly_pc_sav", "snd_pc_sav", "kar_pc_sse", "log_area"]
START, TRAIN_END, END = "1980-10-01", "1997-09-30", "2018-09-30"
SEQ, LEAD, P_WITHHOLD = 365, 3, 0.25
torch.manual_seed(0); np.random.seed(0)


def attributes(subset):
    a = [pd.read_csv(CAR / "attributes" / subset / f"attributes_{k}_{subset}.csv") for k in ("other", "caravan", "hydroatlas")]
    return a[0].merge(a[1], on="gauge_id").merge(a[2], on="gauge_id")


def region_of(lon, lat):
    """HydroBASINS level-3 id of the polygon containing each point (None outside)."""
    import geopandas as gpd
    h = pd.concat([gpd.read_file(DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    tree = STRtree(list(h.geometry)); ids = h.HYBAS_ID.astype(str).to_numpy()
    out = []
    for x, y in zip(lon, lat):
        hit = tree.query(Point(x, y), predicate="within")
        out.append(ids[hit[0]] if len(hit) else None)
    return out


def load_q(gid):
    """Streamflow only (fast coverage check)."""
    sub = gid.split("_")[0]
    with xr.open_dataset(CAR / "timeseries" / "netcdf" / sub / f"{gid}.nc") as ds:
        q = ds["streamflow"].sel(date=slice(START, END)).to_series()
    return q.reindex(pd.date_range(START, END, freq="D"))


def load_series(gid):
    sub = gid.split("_")[0]
    with xr.open_dataset(CAR / "timeseries" / "netcdf" / sub / f"{gid}.nc") as ds:
        d = ds[DYN + ["streamflow"]].sel(date=slice(START, END)).to_dataframe()
    return d.reindex(pd.date_range(START, END, freq="D"))


def select_basins(max_per_region, min_per_region, seed=0):
    cam, hys = attributes("camels"), attributes("hysets")
    hys = hys[hys.country.isin(["United States of America", "Canada"])]
    hys = hys[~hys.gauge_id.str.replace("hysets_", "").isin(cam.gauge_id.str.replace("camels_", ""))]
    A = pd.concat([cam, hys], ignore_index=True)
    A = A[A.area.between(50, 5000) & (A.dor_pc_pva < 100)]                       # HydroATLAS dor in 0.1% units
    A["region"] = region_of(A.gauge_lon, A.gauge_lat)
    A = A[A.region.notna()]
    A = A.sample(frac=1, random_state=seed).groupby("region").head(3 * max_per_region)
    keep = []
    for gid in A.gauge_id:                                                        # coverage check on the series
        q = load_q(gid)
        tr, ev = q[:TRAIN_END].iloc[365:], q[pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1):]
        last = ev.last_valid_index()
        if tr.notna().mean() >= 0.8 and last is not None and ev[:last].notna().mean() >= 0.6 and last >= pd.Timestamp("2008-09-30"):
            keep.append(gid)
    A = A[A.gauge_id.isin(keep)]
    n = A.region.value_counts()
    A = A[A.region.isin(n[n >= min_per_region].index)]
    A = A.sample(frac=1, random_state=seed + 1).groupby("region").head(max_per_region)
    A["log_area"] = np.log(A.area)
    return A.reset_index(drop=True)


class Model(nn.Module):
    def __init__(self, n_in, hidden=128, dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-per-region", type=int, default=150)
    ap.add_argument("--min-per-region", type=int, default=10)
    ap.add_argument("--batches", type=int, default=1000, help="batches per epoch")
    ap.add_argument("--dev", action="store_true", help="120 CAMELS basins (code and skill check)")
    ap.add_argument("--train-end", default=TRAIN_END, help="last training day (end of a water year)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--basins", default=None, help="reuse a basin list (csv in the data root) instead of selecting")
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if a.basins:
        A = pd.read_csv(DATA / a.basins, dtype={"region": str})
    elif a.dev:
        A = attributes("camels"); A = A[A.area.between(50, 5000)].sample(120, random_state=0)
        A = A.copy(); A["log_area"] = np.log(A.area); A["region"] = region_of(A.gauge_lon, A.gauge_lat)
    else:
        A = select_basins(a.max_per_region, a.min_per_region)
    print(f"{len(A)} basins ({A.country.value_counts().to_dict()}); per region: {A.region.value_counts().to_dict()} "
          f"({time.time() - t0:.0f} s)", flush=True)
    S = [load_series(g) for g in A.gauge_id]
    X = np.stack([s[DYN].to_numpy(np.float32) for s in S])                       # basins x days x features
    Q = np.stack([s.streamflow.to_numpy(np.float32) for s in S])
    dates = S[0].index
    tr_end = dates.get_loc(pd.Timestamp(a.train_end))
    Y = np.full(Q.shape, np.nan, np.float32)                                     # highest flow of days t+1 ... t+LEAD
    Y[:, :-LEAD] = np.max(np.stack([Q[:, k:Q.shape[1] - LEAD + k] for k in range(1, LEAD + 1)]), axis=0)   # NaN if any missing
    X = np.where(np.isfinite(X), X, np.nan)
    mu, sd = np.nanmean(X[:, :tr_end + 1], axis=(0, 1)), np.nanstd(X[:, :tr_end + 1], axis=(0, 1)) + 1e-6
    X = np.nan_to_num((X - mu) / sd)
    St = A[STAT].to_numpy(np.float32)
    smu, ssd = np.nanmean(St, 0), np.nanstd(St, 0) + 1e-6
    St = np.nan_to_num((St - smu) / ssd)
    qmu, qsd = np.nanmean(Q[:, :tr_end + 1]), np.nanstd(Q[:, :tr_end + 1])
    Qn, Yn = (Q - qmu) / qsd, (Y - qmu) / qsd
    X = np.concatenate([X, np.nan_to_num(Qn)[..., None], np.isnan(Qn)[..., None].astype(np.float32)], -1)   # flow up to t, missing flag
    bstd = np.nanstd(Yn[:, :tr_end + 1 - LEAD], axis=1)
    # training samples: (basin, issue day) with an observed target window that ends within the training period
    bi, di = np.where(np.isfinite(Yn[:, SEQ:tr_end + 1 - LEAD]))
    di = di + SEQ
    print(f"{len(bi):,} training samples; inputs {X.shape}", flush=True)
    model = Model(X.shape[-1] + len(STAT)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[int(a.epochs * 0.5), int(a.epochs * 0.8)], gamma=0.3)
    Xt = torch.from_numpy(X); St_t = torch.from_numpy(St)
    for ep in range(a.epochs):
        model.train(); tot = 0.0; te = time.time()
        for _ in range(a.batches):
            k = np.random.randint(0, len(bi), 256)
            b, d = bi[k], di[k]
            idx = d[:, None] + np.arange(-SEQ + 1, 1)[None, :]
            xd = Xt[b[:, None], idx].clone()
            cut = SEQ - np.random.randint(1, SEQ + 1, len(b))                     # withhold flow input from day `cut` on
            hold = torch.from_numpy((np.random.rand(len(b)) < P_WITHHOLD)[:, None] & (np.arange(SEQ)[None, :] >= cut[:, None]))
            xd[..., -2] = torch.where(hold, 0.0, xd[..., -2]); xd[..., -1] = torch.where(hold, 1.0, xd[..., -1])
            xb = torch.cat([xd, St_t[b][:, None, :].expand(-1, SEQ, -1)], -1).to(dev)
            yb = torch.from_numpy(Yn[b, d]).to(dev); wb = torch.from_numpy(1.0 / (bstd[b] + 0.1) ** 2).float().to(dev)
            pred = model(xb)[:, -1]
            loss = (wb * (pred - yb) ** 2).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item()
        sched.step()
        print(f"epoch {ep + 1}/{a.epochs}: NSE* loss {tot / a.batches:.4f} ({time.time() - te:.0f} s)", flush=True)
    # prediction: 730-day windows, stride 365, keep the last 365 outputs
    model.eval(); P = np.full(Q.shape, np.nan, np.float32)
    with torch.no_grad():
        for b in range(len(A)):
            for s0 in range(0, X.shape[1] - 365, 365):
                e = min(s0 + 730, X.shape[1])
                xb = torch.cat([Xt[b, s0:e], St_t[b][None, :].expand(e - s0, -1)], -1)[None].to(dev)
                out = model(xb)[0].cpu().numpy() * qsd + qmu
                keep = slice(max(e - 365, s0 + 365) - s0, e - s0) if s0 > 0 else slice(0, e - s0)
                P[b, s0 + keep.start:s0 + keep.stop] = np.maximum(out[keep], 0)
    tag = "_dev" if a.dev else a.tag
    torch.save(model.state_dict(), DATA / f"lstm{tag}.pt")
    A.to_csv(DATA / f"basins{tag}.csv", index=False)
    long = pd.DataFrame({"gauge_id": np.repeat(A.gauge_id.to_numpy(), len(dates)), "date": np.tile(dates, len(A)),
                         "q_obs": Q.ravel(), "y_obs": Y.ravel(), "q_pred": P.ravel()})
    long.to_parquet(DATA / f"pred{tag}.parquet", index=False)
    ev = long[long.date > a.train_end].dropna()
    nse = lambda f: ev.groupby("gauge_id").apply(lambda g: 1 - ((g[f] - g.y_obs) ** 2).sum() / ((g.y_obs - g.y_obs.mean()) ** 2).sum(),
                                                 include_groups=False)
    m, pers = nse("q_pred"), nse("q_obs")
    print(f"evaluation-years NSE of the {LEAD}-day peak: LSTM median {m.median():.3f} (share > 0.5: {(m > 0.5).mean():.2f}); "
          f"persistence (today's flow) median {pers.median():.3f} ({time.time() - t0:.0f} s total)")


if __name__ == "__main__":
    main()
