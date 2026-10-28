"""Method figure for Section 2 (2026-10-26): standard CRC vs GeoCRC on simulated events in four abstract regions
(illustrative numbers, seeded; no particular hazard). Draft of Figure 2: since 2026-10-27 figures/fig_method.pdf is
the hand-edited version (Affinity), so this script writes only out/method_draft.*.

Regions A, B and C have n = 10 past units (region-periods), region D only 2; every unit holds exactly 3 events. An
event's score is beta by region (A low, B middle, C high, D middle); the seed puts B's own threshold clearly apart
from the single one. The rule acts when the score reaches lambda; an event
below lambda is missed, and the loss of a unit is its share of events missed. Top: the risk of Eq. (1),
(sum_i L_i + B) / (n + 1), against lambda; it starts at the imagined unit's B / (n + 1) (grey), and each missed event adds
one equal step, so the curves count the red dots below. (a) all 32 units, stacked by region and labelled on the right;
the coloured column at lambda-hat splits its risk by region. (b) each region on its own units; D starts at
1/3 > alpha and is deferred. Bottom: the events, red if missed; the panels touch, so each threshold runs from its
risk curve down into the event rows (in b, into its own region's row).

    python fig_method.py [out_dir]      # default: out/  ->  method_draft.pdf, method_draft.png
"""
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out"   # never figures/: hand-edited

# Text sizes as printed in Figure 1 (figures/fig_concept.pdf): it is 1060 pt wide, this figure 7.2 in, and both are set at
# the text width, so concept's 12 pt labels, 11 pt minor labels and 20 pt panel titles scale by K.
K = 7.2 * 72 / 1060.08
BASE, SMALL, TITLE = 12 * K, 11 * K, 20 * K                      # 5.9, 5.4 and 9.8 pt


def aptos(bold=False):
    """Figure 1's title font (Aptos); Arial if it is not installed."""
    f = Path.home() / "Library/Fonts" / ("Aptos-Bold.ttf" if bold else "Aptos.ttf")
    fp = mpl.font_manager.FontProperties(fname=str(f)) if f.exists() else \
        mpl.font_manager.FontProperties(family="Arial", weight="bold" if bold else "normal")
    fp.set_size(TITLE)
    return fp


mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": BASE, "axes.linewidth": 0.6,
                     "axes.labelsize": BASE, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.2, "pdf.fonttype": 42, "hatch.linewidth": 0.5,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"})
C_TXT, C_SUB, C_NAT, C_ALPHA, C_LINE = "#2B2B2B", "#666666", "#A0A0A0", "#D9534F", "#3A3A3A"   # a light palette
C_MISS, C_WARN, C_OK, C_BAD, MISS_BG, C_DEFER = "#E8837A", "#6AA9DA", "#2E9E6A", "#D64545", "#FDF0EE", "#C4C4C4"
C_FLOOR = "#D9D9D9"                                               # the imagined unit's B / (n + 1)
REGC = {"A": "#F0A848", "B": "#3DB39A", "C": "#D68DB5", "D": "#A8A8A8"}   # lighter Okabe-Ito hues, one per region
ALPHA, B, PER_UNIT = 0.3, 1.0, 3
UNITS = {"A": 10, "B": 10, "C": 10, "D": 2}
GRID = np.linspace(1.0, 0.0, 101)                                # least cautious first
LAMS = np.linspace(0, 1, 1001)

# ---------------------------------------------------------------- simulated past units (3 events each)
rng = np.random.default_rng(192)
SKILL = {"A": (3, 7), "B": (5, 5), "C": (6, 2), "D": (5, 4)}     # beta parameters of the scores
EV = {g: {i: np.sort(rng.beta(*SKILL[g], PER_UNIT)) for i in range(UNITS[g])} for g in UNITS}
ALL = {(g, i): r for g in EV for i, r in EV[g].items()}         # standard CRC: all 32 units of the territory
ROWS = list(EV)


def risk(by, lam):
    """Eq. (1): (sum of the units' shares missed + B) / (n + 1)."""
    return (sum(np.mean(r < lam) for r in by.values()) + B) / (len(by) + 1)


def choose(by):
    """Highest lambda with risk within alpha; None (defer) if no lambda qualifies."""
    return next((lam for lam in GRID if risk(by, lam) <= ALPHA + 1e-12), None)


def missed(by, lam):
    return sum(int(np.sum(r < lam)) for r in by.values())


def budget(by):
    """With equal units, risk <= alpha exactly when at most this many events are missed."""
    return (ALPHA * (len(by) + 1) - B) * PER_UNIT


L_ALL, L_REG = choose(ALL), {g: choose(v) for g, v in EV.items()}
BUD_ALL, BUD = budget(ALL), {g: budget(EV[g]) for g in EV}
assert np.isclose(BUD_ALL, 26.7) and np.isclose(BUD["A"], 6.9) and BUD["D"] < 0 and L_REG["D"] is None
for by, lam, bud in [(ALL, L_ALL, BUD_ALL)] + [(EV[g], L_REG[g], BUD[g]) for g in "ABC"]:
    assert (risk(by, lam) <= ALPHA + 1e-12) == (missed(by, lam) <= bud + 1e-9)
for by, lam in [(ALL, L_ALL)] + [(EV[g], L_REG[g]) for g in "ABC"]:   # the curve steps over alpha within one grid step,
    assert risk(by, lam + 0.01) > ALPHA                              # so the dots sit on alpha at lambda-hat
R_ALL = {g: risk(EV[g], L_ALL) for g in ROWS}
assert L_REG["B"] - L_ALL > 0.05 and L_REG["A"] < L_ALL < L_REG["C"] and R_ALL["A"] > ALPHA and R_ALL["C"] < ALPHA and R_ALL["D"] > ALPHA


def pct(x):
    return f"{100 * x:.0f}%"


fig = plt.figure(figsize=(7.2, 4.3))
jit = np.random.default_rng(6)


def header(x, y, letter, title):
    """As in Figure 1: a bold panel letter, then the title in regular weight, both in Aptos."""
    t = fig.text(x, y, letter, fontproperties=aptos(bold=True), va="top")
    fig.canvas.draw()
    x1 = fig.transFigure.inverted().transform(t.get_window_extent().corners()[-1])[0]
    fig.text(x1 + 0.006, y, title, fontproperties=aptos(), va="top")


def frame(ax, xlabel=False):
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"] if xlabel else [])
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def shares(by):
    """Each unit's share of events below lambda, on LAMS."""
    return {u: np.searchsorted(r, LAMS, side="left") / len(r) for u, r in by.items()}


def risk_frame(ax):
    frame(ax)
    ax.set_ylim(0, 1.02); ax.set_yticks([0, ALPHA, 1]); ax.set_yticklabels(["0", "α", "1"])
    ax.get_yticklabels()[1].set_color(C_ALPHA)
    ax.axhline(ALPHA, color=C_ALPHA, lw=0.8, ls=(0, (3, 1.5)), zorder=4)
    ax.set_ylabel("risk", labelpad=2)
    ax.tick_params(axis="x", length=0)                            # the event rows below carry the score axis


def stacked_panel(x0):
    """Eq. (1) on all 32 units: the imagined unit's B / (n + 1) at the bottom, then each region's part
    (its units' shares below lambda / (n + 1)); the top of the stack is the risk."""
    ax = fig.add_axes([x0, 0.50, 0.33, 0.415])
    risk_frame(ax)
    sh, n1 = shares(ALL), len(ALL) + 1
    base = np.full(len(LAMS), B / n1)
    ax.fill_between(LAMS, 0, base, color=C_FLOOR, lw=0, zorder=1)
    ax.text(1.03, B / n1 / 2, "imagined unit", transform=ax.get_yaxis_transform(), va="center", size=SMALL, color=C_SUB)
    col, lo = [], B / n1                                         # the column at lambda-hat: each region's part of the risk
    for g in ROWS:
        part = sum(v for (gg, _), v in sh.items() if gg == g) / n1
        if L_REG[g] is None:                                      # the deferred region: hatched, as its row in (b)
            ax.fill_between(LAMS, base, base + part, fc="white", ec="#BDBDBD", hatch="//////", lw=0, zorder=2)
        else:
            ax.fill_between(LAMS, base, base + part, color=REGC[g], alpha=0.5, lw=0, zorder=2)
        ax.plot(LAMS, base + part, color=REGC[g], lw=0.6, alpha=0.7, zorder=2.5)   # a faint border on top of each band
        ax.text(1.03, base[-1] + part[-1] / 2, g, transform=ax.get_yaxis_transform(), va="center", size=BASE,
                weight="bold", color=REGC[g])                     # labels at the right end of the bands
        hi = lo + sum(np.mean(r < L_ALL) for r in EV[g].values()) / n1
        col.append((g, lo, hi)); lo = hi
        base = base + part
    assert np.allclose(base, [risk(ALL, l) for l in LAMS]) and np.isclose(lo, risk(ALL, L_ALL))
    ax.plot(LAMS, base, color=C_LINE, lw=1.2, zorder=3)
    w = 0.028
    ax.add_patch(mpl.patches.Rectangle((L_ALL - w / 2, 0), w, B / n1, color=C_FLOOR, lw=0, zorder=4))
    for g, y0, y1 in col:
        ax.add_patch(mpl.patches.Rectangle((L_ALL - w / 2, y0), w, y1 - y0, fc=REGC[g], ec="white", lw=0.3, zorder=4))
    ax.plot([L_ALL, L_ALL], [lo, ALPHA], color=C_LINE, lw=1.0, zorder=4)
    ax.plot([L_ALL], [ALPHA], "o", ms=4.5, color=C_LINE, mec="white", mew=0.7, zorder=6)   # where the curve steps over alpha
    rk, ok = risk(ALL, L_ALL), risk(ALL, L_ALL) <= ALPHA + 1e-9   # the pooled risk: within alpha, unlike rows A and D
    ax.text(L_ALL - 0.03, ALPHA + 0.03, ("✓ " if ok else "✗ ") + pct(rk), ha="right", va="bottom", size=BASE,
            weight="bold", color=C_OK if ok else C_BAD)
    ax.text(L_ALL - 0.03, ALPHA + 0.085, "all regions", ha="right", va="bottom", size=SMALL, color=C_SUB)
    ax.text(L_ALL, 1.03, r"$\hat\lambda$", transform=ax.get_xaxis_transform(), ha="center", va="bottom", size=BASE)
    return ax


def region_panel(x0):
    """Eq. (1) for each region on its own units; each curve starts at its region's B / (n_g + 1)."""
    ax = fig.add_axes([x0, 0.50, 0.33, 0.415])
    risk_frame(ax)
    ax.fill_between(LAMS, 0, B / (UNITS["A"] + 1), color=C_FLOOR, lw=0, zorder=1)
    for g in ROWS:
        rk = (sum(shares(EV[g]).values()) + B) / (UNITS[g] + 1)
        ax.plot(LAMS, rk, color=REGC[g], lw=0.9, zorder=3)
        if L_REG[g] is None:                                      # a deferred region: label where its curve starts
            ax.text(0.02, rk[0] + 0.05, g, size=BASE, weight="bold", va="bottom", ha="left", color=REGC[g])
        else:                                                     # label each curve beside it, clear of D
            side, h = {"B": (1, 0.75)}.get(g, (-1, 0.6))
            k = min(np.searchsorted(rk, h), len(LAMS) - 1)
            ax.text(LAMS[k] + 0.02 * side, h, g, size=BASE, weight="bold", va="center",
                    ha="left" if side > 0 else "right", color=REGC[g])
        lam = L_REG[g]
        if lam is not None:
            ax.plot([lam, lam], [0, ALPHA], color=REGC[g], lw=1.0, zorder=2)
            ax.plot([lam], [ALPHA], "o", ms=4.5, color=REGC[g], mec="white", mew=0.7, zorder=6)   # curve steps over alpha
            ax.text(lam, 1.03, r"$\hat\lambda_{" + g + "}$", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", size=BASE, color=REGC[g])
    ax.axvline(L_ALL, color=C_NAT, lw=0.8, ls=(0, (2, 1.5)), zorder=1)
    return ax


def strips(x0, lines, ylabels):
    ax = fig.add_axes([x0, 0.11, 0.33, 0.39])
    top = len(ROWS) - 0.4
    frame(ax, xlabel=True); ax.set_ylim(-0.6, top)
    single = len(set(lines.values())) == 1                       # (a): one threshold, one line through every row
    for i, g in enumerate(ROWS):
        yc, lam = len(ROWS) - 1 - i, lines[g]
        r = np.concatenate(list(EV[g].values()))
        y = yc + jit.uniform(-0.36, 0.36, len(r))
        if lam is None:                                           # deferred: no threshold, the experts decide
            ax.add_patch(mpl.patches.Rectangle((0, yc - 0.42), 1, 0.84, fc="white", ec="#BDBDBD", hatch="//////",
                                               lw=0.5, zorder=0))          # hatched, as deferral in the case figures
            ax.scatter(r, y, s=16, color=C_DEFER, lw=0, zorder=3)
            ax.text(1.03, yc, "defer", transform=ax.get_yaxis_transform(), va="center", size=BASE, color=C_SUB,
                    weight="bold")
            continue
        ax.add_patch(mpl.patches.Rectangle((0, yc - 0.42), lam, 0.84, color=MISS_BG, lw=0, zorder=0))
        ax.scatter(r, y, s=18, c=np.where(r < lam, C_MISS, C_WARN), alpha=0.9, lw=0, zorder=3)
        if not single:                                            # (b): each region's own threshold, in its colour
            ax.plot([lam, lam], [yc - 0.46, yc + 0.46], color=REGC[g], lw=1.2, zorder=5)
        rk = risk(EV[g], lam); ok = rk <= ALPHA + 1e-9
        ax.text(1.03, yc, ("✓ " if ok else "✗ ") + pct(rk), transform=ax.get_yaxis_transform(), va="center", size=BASE,
                color=C_OK if ok else C_BAD, weight="bold")
    if single:
        ax.plot([lines[ROWS[0]]] * 2, [-0.6, top], color=C_LINE, lw=1.1, zorder=5)
    ax.set_yticks([len(ROWS) - 1 - i for i in range(len(ROWS))])
    ax.set_yticklabels(ROWS if ylabels else [], size=BASE, weight="bold")
    for lab, g in zip(ax.get_yticklabels(), ROWS):
        lab.set_color(REGC[g])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("score", labelpad=2)
    return ax


# ---- (a) standard CRC: all units of all regions
header(0.012, 0.99, "a", "Standard CRC: one threshold for all regions")
stacked_panel(0.12)
strips(0.12, {g: L_ALL for g in ROWS}, True)

# ---- (b) GeoCRC: each region on its own units
header(0.53, 0.99, "b", "GeoCRC: one threshold per region")
region_panel(0.60)
ax = strips(0.60, L_REG, True)
ax.axvline(L_ALL, color=C_NAT, lw=0.8, ls=(0, (2, 1.5)), zorder=4)

OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "method_draft.pdf")
fig.savefig(OUT / "method_draft.png", dpi=300)
print(f"missed at one lambda: " + ", ".join(f"{g} {missed(EV[g], L_ALL)}" for g in ROWS) + f" of {BUD_ALL:.0f}")
print(f"floors: all 1/{len(ALL) + 1}, A-C 1/{UNITS['A'] + 1}, D 1/{UNITS['D'] + 1} | one lambda {L_ALL:.2f} | " +
      " | ".join(f"{g}: own {L_REG[g] if L_REG[g] is None else round(L_REG[g], 2)} "
                 f"({'defer' if L_REG[g] is None else pct(risk(EV[g], L_REG[g]))}), at one lambda {pct(R_ALL[g])}"
                 for g in ROWS))
