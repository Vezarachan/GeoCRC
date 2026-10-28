"""Per-flood extract for the Section 2 method figure (EXP-005-risk-budget/fig_method.py), 2026-10-26.

fig_extract_floods.csv: every flood (a run of days with observed flow >= the basin's 2-year flow, as in run.py) that
starts in water years 1998-2018 (R6 X8; 1998-2013 before), with r = the highest forecast over the 1-3 evenings before its first day, divided by
the model's own 2-year flow. In run.basin_counts a flood is warned at multiplier lambda exactly when r >= lambda, so the
share of a unit's floods with r < lambda is the unit's loss. Columns: gauge_id, region, wy, r.

Checks: the settings for water year 2013 at alpha 0.3, from water-year units (standard CRC) and from region-year units
(GeoCRC), equal those in fig_extract_example.csv and in run.py's units.csv. A region-year without floods has no loss and
does not calibrate (R6 X1).

    python fig_extract_floods.py
"""
import numpy as np
import pandas as pd

import run as R

GRID_M = R.MULTS["miss"]                                     # least cautious first: 5.0 ... 0.1, then 0 (every day)


def crc_setting(losses, alpha=0.3):
    """Largest multiplier whose average loss with one imagined unit of loss 1 is within alpha (None: defer)."""
    L = np.asarray(losses)
    if len(L) < 3:                                           # floor at alpha 0.3: deferral
        return None
    avg = (L.sum(axis=0) + 1) / (len(L) + 1)
    ok = np.nonzero(avg <= alpha + 1e-12)[0]
    return GRID_M[ok[0]] if len(ok) else None


def unit_loss(r):
    """None for a unit without floods (no loss; it does not calibrate, R6 X1)."""
    return np.array([np.mean(r < m) for m in GRID_M]) if len(r) else None


def main():
    P = pd.read_parquet(R.DATA / "pred.parquet")
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    reg = dict(zip(B.gauge_id, B.region))
    rows = []
    for gid, g in P.groupby("gauge_id", sort=False):
        if gid not in reg:
            continue
        wy = R.water_year(g.date)
        q2, q2p = R.q2_of(g, wy)
        if not (np.isfinite(q2) and q2p > 0):
            continue
        q, p = g.q_obs.to_numpy(), np.nan_to_num(g.q_pred.to_numpy(), nan=-1.0)
        fs, _ = R.runs(np.nan_to_num(q, nan=-1) >= q2)
        fs = fs[(wy[fs] >= R.CALIB_FROM) & (wy[fs] <= 2018)]
        for s in fs:
            w = p[max(s - R.LEAD, 0):s]
            rows.append((gid, reg[gid], int(wy[s]), float(w.max() / q2p) if len(w) else -np.inf))
    F = pd.DataFrame(rows, columns=["gauge_id", "region", "wy", "r"])
    F.to_csv(R.HERE / "fig_extract_floods.csv", index=False)

    ex = pd.read_csv(R.HERE / "fig_extract_example.csv").iloc[0]
    past = F[F.wy < 2013]
    def losses(d):
        return [L for L in (unit_loss(d.r[d.wy == y].to_numpy()) for y in range(1998, 2013)) if L is not None]
    m_nat = crc_setting(losses(past))
    regions = sorted(B.region.dropna().unique())
    m_reg = {g: crc_setting(losses(past[past.region == g])) for g in ("7030049270", "7030073620")}
    print(f"floods {len(F)} | national {m_nat:.4f} (example {ex.m_nat:.4f}) | Rio Grande {m_reg['7030049270']:.4f} "
          f"(example {ex.m_reg:.4f}) | Great Basin {m_reg['7030073620']:.4f} | regions {len(regions)}")
    assert np.isclose(m_nat, ex.m_nat) and np.isclose(m_reg["7030049270"], ex.m_reg)
    U = pd.read_csv(R.HERE / "units.csv", dtype={"region": str})
    u = U[(U.scheme == "RegimeCRC (HydroBASINS)") & (U.alpha == 0.3) & (U.wy == 2013)].set_index("region").m
    assert np.isclose(m_reg["7030073620"], u["7030073620"]) and np.isclose(m_reg["7030049270"], u["7030049270"])


if __name__ == "__main__":
    main()
