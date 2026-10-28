"""R1 FL7: the LSTM's static climate indices are Caravan values over 1981-2020, i.e. they include the evaluation years.
How much do they differ from indices computed on the training water years 1982-1997 only, and does it matter?

Step 1 (indices): for the 8 climate indices in train.STAT, recompute them from the Caravan ERA5-Land daily series over
1981-01-01 ... 2020-12-31 (this reproduces Caravan's values; check printed) and over water years 1982-1997. frac_snow
cannot be reproduced from the released series (Caravan's value differs from every temperature-threshold definition
tried; it probably uses ERA5-Land snowfall), so its training-period value is Caravan's value times the ratio of the
temperature-based fraction (P on days with mean temperature < 0 C) in 1982-1997 to that in 1981-2020.
Step 2 (--predict): run the trained LSTM (lstm.pt, no retraining) with the training-period indices in place of the
Caravan ones, normalised with the same statistics as in training; write pred_fl7.parquet and basins_fl7.csv to the data
root, then `python run.py --tag _fl7` scores the same schemes (outputs *_fl7.csv here).
Output: fl7_static_indices.csv (per basin: Caravan, reproduced and 1982-1997 values).

    python fl7_static_indices.py [--predict]
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as T

CLIM = ["p_mean", "pet_mean_FAO_PM", "aridity_FAO_PM", "frac_snow", "high_prec_freq", "high_prec_dur", "low_prec_freq",
        "seasonality_FAO_PM"]
FULL, TRAIN = ("1981-01-01", "2020-12-31"), ("1981-10-01", "1997-09-30")


def runs_mean(m):
    d = np.diff(np.r_[0, np.asarray(m, int), 0]); s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return float((e - s).mean()) if len(s) else 0.0


def indices(d):
    P, E, Tm = d.total_precipitation_sum, d.potential_evaporation_sum_FAO_PENMAN_MONTEITH, d.temperature_2m_mean
    pm = P.mean(); hp = P >= 5 * pm
    mP, mE = P.groupby(P.index.month).mean(), E.groupby(E.index.month).mean()
    mi = np.where(mP > mE, 1 - mE / mP, np.where(mP < mE, mP / mE - 1, 0.0))        # Knoben et al. (2018) monthly index
    return dict(p_mean=pm, pet_mean_FAO_PM=E.mean(), aridity_FAO_PM=E.mean() / pm, frac_snow_t0=P[Tm < 0].sum() / P.sum(),
                high_prec_freq=hp.mean(), high_prec_dur=runs_mean(hp), low_prec_freq=(P < 1).mean(),
                seasonality_FAO_PM=mi.max() - mi.min())


def compute(A):
    rows = []
    for g in A.gauge_id:
        with xr.open_dataset(T.CAR / "timeseries" / "netcdf" / g.split("_")[0] / f"{g}.nc") as ds:
            d = ds[["total_precipitation_sum", "potential_evaporation_sum_FAO_PENMAN_MONTEITH", "temperature_2m_mean"]].to_dataframe()
        f, t = indices(d.loc[FULL[0]:FULL[1]]), indices(d.loc[TRAIN[0]:TRAIN[1]])
        rows.append({"gauge_id": g, **{f"{k}_full": v for k, v in f.items()}, **{f"{k}_train": v for k, v in t.items()}})
    R = pd.DataFrame(rows).merge(A[["gauge_id", "region"] + CLIM].rename(columns={c: f"{c}_caravan" for c in CLIM}), on="gauge_id")
    ratio = np.where(R.frac_snow_t0_full > 0, R.frac_snow_t0_train / R.frac_snow_t0_full.where(R.frac_snow_t0_full > 0), 1.0)
    R["frac_snow_train"] = np.clip(R.frac_snow_caravan * ratio, 0, 1)
    return R


def report(R):
    rows = []
    for c in CLIM:
        car, tr = R[f"{c}_caravan"], R[f"{c}_train"]
        rep = R.get(f"{c}_full")
        rows.append(dict(index=c, reproduced_max_rel_err=float((np.abs(rep - car) / car.abs().clip(lower=1e-9)).max()) if rep is not None else np.nan,
                         median_abs_rel_diff=float(np.median(np.abs(tr - car) / car.abs().clip(lower=1e-9))),
                         p95_abs_rel_diff=float(np.quantile(np.abs(tr - car) / car.abs().clip(lower=1e-9), 0.95)),
                         median_shift_in_sd=float(np.median(np.abs(tr - car)) / car.std()), corr=float(np.corrcoef(tr, car)[0, 1])))
    return pd.DataFrame(rows)


def predict(R):
    """Inference with the training-period indices (same inputs and normalisation as train.py; no retraining)."""
    import torch
    A = pd.read_csv(T.DATA / "basins.csv", dtype={"region": str})
    S = [T.load_series(g) for g in A.gauge_id]
    X = np.stack([s[T.DYN].to_numpy(np.float32) for s in S]); Q = np.stack([s.streamflow.to_numpy(np.float32) for s in S])
    dates = S[0].index; tr_end = dates.get_loc(pd.Timestamp(T.TRAIN_END))
    X = np.where(np.isfinite(X), X, np.nan)
    mu, sd = np.nanmean(X[:, :tr_end + 1], axis=(0, 1)), np.nanstd(X[:, :tr_end + 1], axis=(0, 1)) + 1e-6
    X = np.nan_to_num((X - mu) / sd)
    St0 = A[T.STAT].to_numpy(np.float32)
    smu, ssd = np.nanmean(St0, 0), np.nanstd(St0, 0) + 1e-6                  # training normalisation (Caravan values)
    A2 = A.copy()
    tr = R.set_index("gauge_id")
    for c in CLIM:
        A2[c] = A2.gauge_id.map(tr[f"{c}_train"])
    St = np.nan_to_num((A2[T.STAT].to_numpy(np.float32) - smu) / ssd)
    qmu, qsd = np.nanmean(Q[:, :tr_end + 1]), np.nanstd(Q[:, :tr_end + 1])
    Qn = (Q - qmu) / qsd
    X = np.concatenate([X, np.nan_to_num(Qn)[..., None], np.isnan(Qn)[..., None].astype(np.float32)], -1)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = T.Model(X.shape[-1] + len(T.STAT)).to(dev)
    model.load_state_dict(torch.load(T.DATA / "lstm.pt", map_location=dev)); model.eval()
    Xt = torch.from_numpy(X)

    def infer(St_arr, bs):
        St_t = torch.from_numpy(St_arr)
        P = np.full((len(bs), Q.shape[1]), np.nan, np.float32)
        with torch.no_grad():
            for j, b in enumerate(bs):
                for s0 in range(0, X.shape[1] - 365, 365):
                    e = min(s0 + 730, X.shape[1])
                    xb = torch.cat([Xt[b, s0:e], St_t[b][None, :].expand(e - s0, -1)], -1)[None].to(dev)
                    out = model(xb)[0].cpu().numpy() * qsd + qmu
                    keep = slice(max(e - 365, s0 + 365) - s0, e - s0) if s0 > 0 else slice(0, e - s0)
                    P[j, s0 + keep.start:s0 + keep.stop] = np.maximum(out[keep], 0)
        return P

    # check: the original inputs reproduce pred.parquet for the first 5 basins
    orig = pd.read_parquet(T.DATA / "pred.parquet", columns=["gauge_id", "q_pred"])
    chk = infer(np.nan_to_num((St0 - smu) / ssd), range(5))
    ref = np.stack([orig.q_pred[orig.gauge_id == g].to_numpy() for g in A.gauge_id[:5]])
    print(f"reproduction check (5 basins, original indices): max |diff| {np.nanmax(np.abs(chk - ref)):.2e} mm/day", flush=True)
    P = infer(St, range(len(A)))
    Y = np.full(Q.shape, np.nan, np.float32)
    Y[:, :-T.LEAD] = np.max(np.stack([Q[:, k:Q.shape[1] - T.LEAD + k] for k in range(1, T.LEAD + 1)]), axis=0)
    long = pd.DataFrame({"gauge_id": np.repeat(A.gauge_id.to_numpy(), len(dates)), "date": np.tile(dates, len(A)),
                         "q_obs": Q.ravel(), "y_obs": Y.ravel(), "q_pred": P.ravel()})
    long.to_parquet(T.DATA / "pred_fl7.parquet", index=False)
    A.to_csv(T.DATA / "basins_fl7.csv", index=False)
    old = pd.read_parquet(T.DATA / "pred.parquet", columns=["q_pred"]).q_pred.to_numpy()
    ok = np.isfinite(old) & np.isfinite(long.q_pred.to_numpy())
    d = long.q_pred.to_numpy()[ok] - old[ok]
    print(f"forecast change: median |diff| {np.median(np.abs(d)):.4f} mm/day, 99th pct {np.quantile(np.abs(d), 0.99):.3f}; "
          f"relative to the original forecast, median {np.median(np.abs(d) / np.maximum(old[ok], 0.1)):.3%}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--predict", action="store_true"); a = ap.parse_args()
    A = pd.read_csv(T.DATA / "basins.csv", dtype={"region": str})
    out = HERE / "fl7_static_indices.csv"
    R = pd.read_csv(out) if out.exists() else compute(A)
    R.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(report(R).round(4).to_string(index=False))
    if a.predict:
        predict(R)


if __name__ == "__main__":
    main()
