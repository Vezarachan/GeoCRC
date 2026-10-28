"""Export the two small extracts used by the advisor's flood method figure (figure_redesign_2026-10-13/README.md).

fig_extract_curves.csv   loss curves of every region-year with floods, water years 1998-2018, risk = share of floods not warned
                         (from figures.curves_by_region; identical for every scheme): region, wy, m, loss.
fig_extract_example.csv  one real evening of kind "low" from figures.scenario_cases (a fresh flood warned 1-3 days
                         ahead under its region's level but under neither the highest regional nor the Global level),
                         preferring Rio Grande WY2013, else the best Rio Grande case 2007-2018, else the best case anywhere.
                         Rows offset -3..+3 around evening t; checked: fc < q2p, fc < m_nat q2p, fc >= m_reg q2p and a
                         flood (q_obs >= q2) on one of t+1..t+3.

No result is recomputed differently from run.py / figures.py; alpha 0.3.

    python fig_extracts.py
"""
from __future__ import annotations
import sys
import numpy as np, pandas as pd

sys.argv = sys.argv[:1]                                   # figures.py reads its options from sys.argv at import
import figures as F
R = F.R
RIO = "7030049270"


def main():
    B, U, S, h, order = F.load()
    P, T, AL, FA, MI, Rg, Rc, Ri = F.curves_by_region(B)

    # 1. loss curves
    keep = (Rg.wy >= 1998).to_numpy() & (Rg.wy <= 2018).to_numpy() & R.has_loss(Rc)          # R6 X1: region-years without floods have no curve
    rows = [(str(r), int(w), float(F.MULT[k]), float(Rc[i, k]))
            for i, (r, w) in enumerate(zip(Rg.region, Rg.wy)) if keep[i] for k in range(len(F.MULT))]
    cv = pd.DataFrame(rows, columns=["region", "wy", "m", "loss"])
    cv.to_csv(F.HERE / "fig_extract_curves.csv", index=False)
    print(f"curves: {cv.region.nunique()} regions x {cv.wy.nunique()} water years x {len(F.MULT)} m values -> {len(cv):,} rows")

    # 2. one real "low" evening
    cut = F.regional_cutoffs(Rg, Rc)
    gm = U[(U.scheme == F.GLOBAL) & (U.alpha == F.ALPHA)].groupby("wy").m.first()
    wy_all = R.water_year(P.date)
    rio = B[B.region == RIO]
    tries = [("Rio Grande WY2013", rio, (wy_all <= 1997) | (wy_all == F.YEAR)),
             ("Rio Grande 2007-2018", rio, np.ones(len(P), bool)),
             ("any region", B, np.ones(len(P), bool))]
    case = None
    for label, Bx, pmask in tries:
        Px = P[pmask & P.gauge_id.isin(Bx.gauge_id).to_numpy()]
        got = dict(F.scenario_cases(Bx, Px, cut, gm))
        if "low" in got:
            case, where = got["low"], label
            break
    assert case is not None, "no 'low' case found"
    g = P[P.gauge_id == case["gid"]].reset_index(drop=True)
    w = R.water_year(g.date)
    # scenario_cases indexes the gauge's rows of the frame it was given: map t back to a date, then to the full series
    gx = Px[Px.gauge_id == case["gid"]].reset_index(drop=True)
    date_t = pd.Timestamp(gx.date.iloc[case["t"]])
    t = int(np.where(pd.to_datetime(g.date) == date_t)[0][0])
    q2, q2p, m_reg, wy = case["q2"], case["q2p"], case["m"], case["wy"]
    m_nat = float(gm[wy]); fc = float(g.q_pred.iloc[t])
    off = np.arange(-3, 4)
    ex = pd.DataFrame({"offset": off, "date": pd.to_datetime(g.date.iloc[t + off]).dt.strftime("%Y-%m-%d").to_numpy(),
                       "q_obs": g.q_obs.iloc[t + off].to_numpy()})
    name = B.set_index("gauge_id").gauge_name[case["gid"]]
    ex = ex.assign(date_t=date_t.strftime("%d %b %Y"), gauge=F.gauge_label(name, 40), region=F.NAMES[case["reg"]], wy=wy,
                   fc=fc, q2=q2, q2p=q2p, m_reg=m_reg, m_nat=m_nat, n_past=case["n_past"])
    checks = {"fc < q2p": fc < q2p, "fc < m_nat*q2p": fc < m_nat * q2p, "fc >= m_reg*q2p": fc >= m_reg * q2p,
              "flood on t+1..t+3": bool((ex.q_obs[ex.offset.between(1, 3)] >= q2).any())}
    print("checks:", checks)
    assert all(checks.values()), "example fails the README checks"
    assert int(w[t]) == wy
    ex.to_csv(F.HERE / "fig_extract_example.csv", index=False)
    print(f"example ({where}): {name}, {F.NAMES[case['reg']]}, evening {date_t:%d %b %Y} (WY{wy}); forecast {fc:.2f} = "
          f"{fc / q2p:.2f} x model 2-year flow; m_reg {m_reg:.2f}, m_nat {m_nat:.2f}; peak in t+1..t+3 "
          f"{ex.q_obs[ex.offset.between(1, 3)].max() / q2:.2f} x flood level; {case['n_past']} earlier years")


if __name__ == "__main__":
    main()
