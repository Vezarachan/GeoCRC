"""Draft method figure (2026-10-20): conformal prediction -> conformal risk control -> GeoCRC, on the flood case.

All three panels use the decision of the paper's Figure 1: the evening of 11 Sep 2013 at Black River above Malaga, NM
(Rio Grande region), LSTM forecast of the highest flow of the next 3 days, alpha = 0.3, calibration on water years
1998-2012 (strictly before the decision).
  a CP      score s = |log y - log yhat| of the gauge's past issue days; qhat = ceil((n+1)(1-alpha))-th smallest; 70%
            interval yhat exp(+-qhat) for the next 3 days' peak. It states where the flow will be, not whether to alert.
  b CRC     the decision knob is the alert level m (alert if forecast >= m x the model's 2-year flow); loss of a unit
            (water year, all basins) = share of floods not warned 1-3 days ahead; one m for the territory (the paper's
            'one national CRC'). CP is the special case L = 1{y outside C}.
  c GeoCRC  the same rule with the units of one region: Rio Grande and Great Basin get their own m; with only 2 earlier
            region-years (B / (n + 1) = 1/3 > alpha) no m qualifies and the rule defers.
Curves: EXP-003 run.py (basin_years / pool), cached in cp_crc_extract.npz. Output: out/cp_crc_geocrc.
"""
from __future__ import annotations
import importlib.util, os, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = Path(__file__).resolve().parent
EXP = HERE.parent; ROOT = EXP.parent
sys.path.insert(0, str(ROOT / "src"))
from paperfigs.figstyle import (style, Heads, KNOWN, LATER, ZONE, ZONE_TXT, ALPHA_RED, GEO_BLUE, NAT_GREY, HOLD, WIDTH_IN,
                                REGION_COLS, OK, BAD)

OUT = HERE / "out"                                       # draft, not a paper figure
CACHE = HERE / "cp_crc_extract.npz"
GAUGE, RIO, GB, T0, ALPHA = "hysets_08405500", "7030049270", "7030073620", pd.Timestamp("2013-09-11"), 0.3
CAL = (1998, 2012)


def flood_run():
    spec = importlib.util.spec_from_file_location("flood_run", EXP / "EXP-003-flood-lstm" / "run.py")
    R = importlib.util.module_from_spec(spec); sys.path.insert(0, str(EXP / "EXP-003-flood-lstm")); spec.loader.exec_module(R)
    return R


def extract():
    R = flood_run()
    P = pd.read_parquet(R.DATA / "pred.parquet"); P["date"] = pd.to_datetime(P.date)
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})
    mult = R.MULTS["miss"]
    T, AL, FA, MI, AD = R.basin_years(P, B[["gauge_id", "region"]], mult)
    Y, Yc, _ = R.pool(T, AL, FA, MI, ["wy"], "miss")
    G, Gc, _ = R.pool(T, AL, FA, MI, ["region", "wy"], "miss")
    g = P[P.gauge_id == GAUGE].sort_values("date").reset_index(drop=True)
    q2, q2p = R.q2_of(g, np.asarray(R.water_year(g.date)))
    area = float(B.set_index("gauge_id").area[GAUGE])
    np.savez(CACHE, mult=mult, nat_wy=Y.wy.to_numpy(), nat=Yc, reg=G.region.to_numpy().astype(str), reg_wy=G.wy.to_numpy(),
             regc=Gc, date=g.date.to_numpy().astype("datetime64[D]"), q_obs=g.q_obs.to_numpy(), y_obs=g.y_obs.to_numpy(),
             q_pred=g.q_pred.to_numpy(), q2=q2, q2p=q2p, area=area)


def crc_m(curves, mult, alpha=ALPHA, B=1.0):
    """Least cautious alert level whose inflated mean past loss is <= alpha (NaN = defer)."""
    n = len(curves)
    adj = (curves.sum(0) + B) / (n + 1)
    ok = np.where(adj <= alpha)[0]
    return (mult[ok[0]] if len(ok) else np.nan), adj


def main():
    if not CACHE.exists():
        extract()
    d = np.load(CACHE, allow_pickle=True)
    mult = d["mult"]; f = float(d["area"]) * 1000 / 86400                  # mm/day -> m3/s
    style(); OUT.mkdir(parents=True, exist_ok=True)
    RG_C, GB_C = REGION_COLS[0], REGION_COLS[2]

    # calibration of the three methods (all on water years 1998-2012)
    date = pd.to_datetime(d["date"]); wy = np.where(date.month >= 10, date.year + 1, date.year)
    cal = (wy >= CAL[0]) & (wy <= CAL[1]) & np.isfinite(d["y_obs"]) & (d["y_obs"] > 0) & (d["q_pred"] > 0)
    s_ = np.sort(np.abs(np.log(d["y_obs"][cal]) - np.log(d["q_pred"][cal])))
    n = len(s_); qhat = s_[int(np.ceil((n + 1) * (1 - ALPHA))) - 1]
    C = d["nat"][(d["nat_wy"] >= CAL[0]) & (d["nat_wy"] <= CAL[1])]
    m_nat, adj_nat = crc_m(C, mult)
    reg = {}
    for key, code in (("rg", RIO), ("gb", GB)):
        k = (d["reg"] == code) & (d["reg_wy"] >= CAL[0]) & (d["reg_wy"] <= CAL[1])
        reg[key] = crc_m(d["regc"][k], mult)
    k = (d["reg"] == RIO) & (d["reg_wy"] >= 1998) & (d["reg_wy"] <= 1999)
    m_thin, adj_thin = crc_m(d["regc"][k], mult)
    i0 = int(np.where(date == T0)[0][0]); yhat = d["q_pred"][i0] * f
    lo, hi = yhat * np.exp(-qhat), yhat * np.exp(qhat)
    q2, q2p = float(d["q2"]) * f, float(d["q2p"]) * f
    lv_nat, lv_rg = m_nat * q2p, reg["rg"][0] * q2p

    fig = plt.figure(figsize=(WIDTH_IN, 3.9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.6, 0.78], hspace=0.42, wspace=0.5, left=0.065, right=0.985, top=0.84, bottom=0.02)
    H = Heads(fig)

    # (a) conformal prediction
    ax = fig.add_subplot(gs[0, 0])
    w = slice(i0 - 8, i0 + 7)
    ax.axhspan(q2, 400, color=ZONE, lw=0, zorder=0)
    ax.axhline(q2, color=ZONE_TXT, lw=0.7, ls=(0, (3, 2)))
    ax.text(date[w][-1], q2 * 1.12, "flood level", fontsize=4.9, color=ZONE_TXT, va="bottom", ha="right")
    ax.plot(date[w][:9], d["q_obs"][w][:9] * f, color=KNOWN, lw=1.1, zorder=3)
    ax.plot(date[w][8:], d["q_obs"][w][8:] * f, color=LATER, lw=1.0, zorder=3)
    t1, t3 = T0 + pd.Timedelta(days=1), T0 + pd.Timedelta(days=3)
    ax.fill_between([t1, t3], lo, hi, color="#C9D6EA", lw=0, zorder=1)
    ax.plot([t1, t3], [yhat] * 2, color=KNOWN, lw=0.9, ls=(0, (2.5, 1.5)), zorder=4)
    ax.text(t3 + pd.Timedelta(hours=6), hi * 0.95, f"70% interval\n{lo:.1f}-{hi:.1f}", fontsize=4.9, va="top", color="#2B4A7A")
    ax.axvline(T0, color="#999", lw=0.5, zorder=0)
    ax.text(T0 - pd.Timedelta(hours=6), 250, "decision,\n11 Sep", fontsize=4.6, color="#666", ha="right", va="top")
    for y, col, mk, lab in ((lv_nat, NAT_GREY, "s", f"national level {lv_nat:.1f}"), (lv_rg, RG_C, "o", f"Rio Grande level {lv_rg:.1f}")):
        ax.plot([T0 - pd.Timedelta(days=2.5), T0], [y, y], color=col, lw=0.9, zorder=2)
        ax.plot([T0], [y], mk, color=col, ms=3.2, zorder=5)
        ax.text(T0 - pd.Timedelta(days=2.6), y, lab, fontsize=4.7, color=col, ha="right", va="center")
    ax.set_yscale("log"); ax.set_ylim(0.05, 400)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[5, 11, 17])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.tick_params(labelsize=5.2); ax.set_ylabel("flow at the gauge (m$^3$ s$^{-1}$)", fontsize=5.6)
    ins = ax.inset_axes([0.05, 0.64, 0.3, 0.14])
    ins.hist(s_, bins=40, range=(0, np.quantile(s_, 0.98)), color="#BBBBBB")
    ins.axvline(qhat, color=ALPHA_RED, lw=0.8, ls=(0, (2, 1.5)))
    ins.set_yticks([]); ins.tick_params(labelsize=4.3, length=1.5, pad=1)
    ins.set_title(f"past scores |log y - log $\\hat y$|", fontsize=4.4, pad=1.5, loc="left")
    ins.text(qhat, ins.get_ylim()[1] * 0.8, r" $\hat q$ (70%)", fontsize=4.6, color=ALPHA_RED)
    for sp in ("top", "right", "left"):
        ins.spines[sp].set_visible(False)
    H.add(ax, "a", "Conformal prediction", sub="calibrates an interval for the forecast", y=1.13)

    # (b) CRC, one level for the territory
    ax = fig.add_subplot(gs[0, 1])
    for c in C:
        ax.plot(mult, c, color="#CFCFCF", lw=0.45, drawstyle="steps-post")
    ax.plot(mult, C.mean(0), color=KNOWN, lw=1.1, label="mean past loss")
    ax.plot(mult, adj_nat, color=KNOWN, lw=0.7, ls=(0, (1.5, 1.2)), label="+ finite-sample term")
    ax.axhline(ALPHA, color=ALPHA_RED, lw=0.8, ls=(0, (3, 2))); ax.text(1.97, ALPHA + 0.02, r"$\alpha$", color=ALPHA_RED, fontsize=6)
    ax.plot([m_nat], [ALPHA], "s", color=NAT_GREY, ms=4, zorder=5)
    ax.annotate(f"m = {m_nat:.2f}", (m_nat, ALPHA), xytext=(5, 5), textcoords="offset points", fontsize=5.4, color=NAT_GREY)
    ax.set_xlim(2.0, 0.0); ax.set_ylim(0, 1.02)
    ax.set_xlabel("alert level m  (more alerts →)", fontsize=5.6); ax.set_ylabel("share of floods not warned", fontsize=5.6)
    ax.tick_params(labelsize=5.2)
    ax.legend(fontsize=4.8, loc="lower left", handlelength=1.6, borderaxespad=0.2, title=f"grey: {len(C)} past years, all basins",
              title_fontsize=4.8, alignment="left")
    H.add(ax, "b", "Conformal risk control", sub="calibrates the decision: one alert level", y=1.13)

    # (c) GeoCRC
    ax = fig.add_subplot(gs[0, 2])
    for key, col, lab in (("rg", RG_C, "Rio Grande"), ("gb", GB_C, "Great Basin")):
        m_g, adj_g = reg[key]
        ax.plot(mult, adj_g, color=col, lw=1.1)
        ax.plot([m_g], [ALPHA], "o", color=col, ms=3.8, zorder=5)
    ax.axhspan(ALPHA, 1 / 3, color="#E2E2E2", lw=0, zorder=0)
    ax.plot(mult, adj_thin, color=HOLD, lw=0.9, ls=(0, (2, 1.5)))
    for j, (txt, col) in enumerate(((f"Rio Grande: m = {reg['rg'][0]:.2f}", RG_C), (f"Great Basin: m = {reg['gb'][0]:.2f}", GB_C),
                                   ("dashed: 2 past years only,", HOLD),
                                   ("stays above 1/3: defer", HOLD))):
        ax.text(1.95, 0.25 - j * 0.055, txt, fontsize=4.9, color=col, ha="left", va="center")
    ax.axhline(ALPHA, color=ALPHA_RED, lw=0.8, ls=(0, (3, 2))); ax.text(1.97, ALPHA + 0.045, r"$\alpha$", color=ALPHA_RED, fontsize=6)
    ax.set_xlim(2.0, 0.0); ax.set_ylim(0, 1.02)
    ax.set_xlabel("alert level m  (more alerts →)", fontsize=5.6); ax.set_ylabel("inflated mean past loss", fontsize=5.6)
    ax.tick_params(labelsize=5.2)
    H.add(ax, "c", "GeoCRC", sub="one level per region; defer if history is thin", y=1.13)
    H.share("a", "b", "c")

    # arrows between the columns
    for xa, lab in ((0.345, "loss of the\ndecision"), (0.672, "per\nregion")):
        fig.patches.append(FancyArrowPatch((xa - 0.012, 0.56), (xa + 0.012, 0.56), transform=fig.transFigure, arrowstyle="-|>",
                                           mutation_scale=7, color=KNOWN, lw=0.8))
        fig.text(xa, 0.585, lab, fontsize=4.6, ha="center", va="bottom", color="#333")

    # bottom: guarantee and what it means for the decision of 11 Sep
    texts = [
        ("#EEF2F8", r"$P\{Y_{n+1}\in \hat C(X_{n+1})\}\geq 1-\alpha$",
         f"Flow 0.7-{hi:.1f} m$^3$ s$^{{-1}}$ with 70% coverage: the interval\nstays below the flood level and does not\nsay whether to alert. (Next day: 10.7, a flood.)"),
        ("#F1F1F1", r"$\mathbb{E}[L_{n+1}(\hat\lambda)]\leq\alpha$;  CP is $L=\mathbf{1}\{Y\notin C_\lambda\}$",
         f"Alert where the forecast reaches {m_nat:.2f} x the model's\nflood level. Forecast {yhat:.1f} < {lv_nat:.1f}: no alert, flood missed.\nThe promise holds over the territory, not per region."),
        ("#E9EFF8", r"$\mathbb{E}[L_{n+1}(\hat\lambda_g)]\leq\alpha$ in every region $g$",
         f"Rio Grande alerts at {reg['rg'][0]:.2f} x: forecast {yhat:.1f} > {lv_rg:.1f}, alert,\nflood warned a day ahead. A region with fewer\nthan B/$\\alpha$ - 1 past units gets no level: defer."),
    ]
    for k, (fc, eq, out) in enumerate(texts):
        bx = fig.add_subplot(gs[1, k]); bx.set_axis_off()
        bx.add_patch(FancyBboxPatch((-0.04, 0.0), 1.08, 1.0, boxstyle="round,pad=0.0,rounding_size=0.05", transform=bx.transAxes,
                                    facecolor=fc, edgecolor="none", clip_on=False))
        bx.text(0.0, 0.84, "Guarantee", transform=bx.transAxes, fontsize=5.4, fontweight="bold", va="center")
        bx.text(0.0, 0.64, eq, transform=bx.transAxes, fontsize=6.0, va="center")
        bx.text(0.0, 0.42, out, transform=bx.transAxes, fontsize=5.0, va="top", linespacing=1.3)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"cp_crc_geocrc.{ext}", dpi=400)
    print("wrote", OUT / "cp_crc_geocrc.png", f"qhat {qhat:.3f} (n {n}); m_nat {m_nat:.3f}; rg {reg['rg'][0]:.3f}; "
          f"gb {reg['gb'][0]:.3f}; thin {m_thin}; yhat {yhat:.2f}; levels {lv_nat:.2f} / {lv_rg:.2f}; interval {lo:.2f}-{hi:.2f}")


if __name__ == "__main__":
    main()
