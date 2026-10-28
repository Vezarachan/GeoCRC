"""Visual grammar of the paper's figures (advisor's figure guide, 2026-10-13, section 2), shared by every case.

Colours and marks: one encoding per concept (known = black, learned later = grey, hazard zone = light red, model
prediction = open black marker or dashed black line, rule threshold = dark tick, decision = blue block, DEFER = hatched
grey, good / bad outcome = green / red words, promise alpha = red dashes, GeoCRC = blue). The regions shown in panel b
of a method figure keep one identity colour each (REGION_COLS, equal OKLCH lightness and chroma) across a and b and the
supplement. Rules: hollow circle (no calibration), filled square (one national CRC),
hollow triangle (regional plug-in, supplement only), filled blue circle (GeoCRC).
"""
from __future__ import annotations
import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

KNOWN, LATER, TICK = "#1A1A1A", "#9E9E9E", "#333333"
FORECAST = dict(facecolor="white", edgecolor=KNOWN, linewidth=1.0)               # open marker = model prediction
REGION_COLS = ("#C37A29", "#A262B6", "#18A67B")                                  # lowest, median, highest threshold
ZONE, ZONE_TXT, DECIDE, HOLD = "#F6D5D2", "#A33A32", "#1F4E99", "#6B6B6B"
OK, BAD, ALPHA_RED = "#1B7F4B", "#B3261E", "#B03A3A"
NONE_GREY, NAT_GREY, PLUG, GEO_BLUE = "#A6A6A6", "#7F7F7F", "#5AA0D8", "#1F4E99"
DIV = LinearSegmentedColormap.from_list("risk", ["#2B6CB0", "#EDEDED", "#B2182B"])
SEQ = LinearSegmentedColormap.from_list("cost", ["#F3EEF7", "#5B2A86"])
THR = LinearSegmentedColormap.from_list("thr", ["#DCE6F2", "#0B3C78"])            # a rule's threshold on a map
RULE_MARK = {"none": dict(marker="o", mfc="white", mec=NONE_GREY, color=NONE_GREY, ms=3.6, mew=0.8),
             "national": dict(marker="s", mfc=NAT_GREY, mec=NAT_GREY, color=NAT_GREY, ms=3.3),
             "plugin": dict(marker="^", mfc="white", mec=PLUG, color=PLUG, ms=3.6, mew=0.8),
             "geo": dict(marker="o", mfc=GEO_BLUE, mec=GEO_BLUE, color=GEO_BLUE, ms=4.0)}
WIDTH_IN = 7.09                                                                     # 180 mm
HEAD_PT = 9.8     # panel headers print at about 8.4 pt on the 15.5 cm text width, as in Figures 1 and 2 (at WIDTH_IN)


def head_font(bold=False, size=HEAD_PT):
    """Header face of Figures 1 and 2: Aptos, bold for the panel letter, regular for the title; Arial if not installed."""
    from pathlib import Path
    from matplotlib.font_manager import FontProperties
    f = Path.home() / "Library/Fonts" / ("Aptos-Bold.ttf" if bold else "Aptos.ttf")
    fp = FontProperties(fname=str(f)) if f.exists() else FontProperties(family="Arial", weight="bold" if bold else "normal")
    fp.set_size(size)
    return fp


def head_dx(size=HEAD_PT):
    """Gap (points) from the panel letter's left edge to its title, as in Figure 2."""
    return 0.9 * size


def style():
    mpl.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 6.5, "axes.spines.right": False,
                         "axes.spines.top": False, "axes.linewidth": 0.6, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "legend.frameon": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})


class Heads:
    """Panel headers in the style of Figures 1 and 2: bold Aptos letter, regular Aptos title to its right, optional grey
    subtitle below; rows of panels can share a baseline."""

    def __init__(self, fig, size=HEAD_PT):
        self.fig, self.h, self.size, self.dx = fig, {}, size, head_dx(size)

    def add(self, ax, letter, title, sub=None, y=1.0, dy=0.075, x=0.0):
        from matplotlib.transforms import offset_copy
        f = self.fig
        t0 = ax.text(x, y, letter, transform=ax.transAxes, fontproperties=head_font(True, self.size), va="bottom")
        tt = ax.text(x, y, title, transform=offset_copy(ax.transAxes, fig=f, x=self.dx, units="points"),
                     fontproperties=head_font(False, self.size), va="bottom")
        ts = ax.text(x, y, sub, transform=offset_copy(ax.transAxes, fig=f, x=self.dx, y=-2.5, units="points"), fontsize=5.8,
                     color="#555", va="top", linespacing=1.25) if sub else None          # hangs below the title
        self.h[letter] = (ax, x, (t0, tt, ts))

    def share(self, *letters, sub_gap=2.5, top=None):
        """Put the headers of the given panels on one baseline (the highest, or figure fraction `top`)."""
        from matplotlib.transforms import offset_copy, blended_transform_factory as bt
        f = self.fig
        f.canvas.draw()
        if top is None:
            ys = [self.h[L][2][0].get_window_extent().y0 for L in letters]
            top = f.transFigure.inverted().transform((0, max(ys)))[1]
        for L in letters:
            ax, x, (t0, tt, ts) = self.h[L]
            tr = bt(ax.transAxes, f.transFigure)
            t0.set_transform(tr); t0.set_position((x, top))
            tt.set_transform(offset_copy(tr, fig=f, x=self.dx, units="points")); tt.set_position((x, top))
            if ts is not None:
                ts.set_transform(offset_copy(tr, fig=f, x=self.dx, y=-sub_gap, units="points")); ts.set_position((x, top))
        return top

    def align(self, content, columns=()):
        """Move each letter (with its title and subtitle) to the left edge of its panel's content, tick and axis labels
        included; letters named together in `columns` share the leftmost of their edges."""
        f = self.fig
        f.canvas.draw(); r = f.canvas.get_renderer()
        left = {L: min(a.get_tightbbox(r).x0 for a in axs) for L, axs in content.items()}
        for col in columns:
            m = min(left[L] for L in col)
            for L in col:
                left[L] = m
        for L, xd in left.items():
            ax, _, texts = self.h[L]
            xa = ax.transAxes.inverted().transform((xd, 0))[0]
            for t in texts:
                if t is not None:
                    t.set_x(xa)


def colorbar_with_tick(fig, cax, cmap, norm, label, tick_value=None, tick_label=None, ticks=None, fmt="{:g}", size=5.4):
    """Horizontal colour bar; an optional red tick marks one value (e.g. the single national threshold). `size` is the
    label size; tick labels and the red note are 0.2 pt smaller."""
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=size - 0.2, length=2)
    if ticks is not None:
        cb.set_ticks(ticks); cb.set_ticklabels([fmt.format(t) for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.text(0.0, 1.7, label, fontsize=size, va="bottom", transform=cb.ax.transAxes)
    if tick_value is not None:
        cb.ax.axvline(tick_value, color=BAD, lw=1.2)
        cb.ax.annotate(f"▲ {tick_label}", xy=(tick_value, 0), xycoords=cb.ax.get_xaxis_transform(), xytext=(0, -2 * size),
                       textcoords="offset points", color=BAD, fontsize=size - 0.2, ha="center", va="top")
    return cb


def price_panel(fig, spec, alphas, risk, cost, main, risk_label, cost_label, log_cost=True, cost_ticks=None,
                risk_title=None, cost_title=None, square=False, diag=True, hspace=None):
    """'Price of each alpha' (design B, 2026-10-14): alpha on the x axis; top, the delivered risk (all regions pooled)
    under the promise line risk = alpha; bottom, the cost in decision units. The main-text alpha is marked by a dotted line.
    Returns (top, bottom) axes."""
    alphas, risk, cost = map(np.asarray, (alphas, risk, cost))
    o = np.argsort(alphas); alphas, risk, cost = alphas[o], risk[o], cost[o]
    g = spec.subgridspec(2, 1, hspace=hspace if hspace is not None else (0.30 if cost_title else 0.12))
    a1, a2 = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    lo, hi = (0.0, alphas.max() + 0.05) if diag else (alphas.min() - 0.03, alphas.max() + 0.03)
    for ax in (a1, a2):
        ax.set_xlim(lo, hi); ax.axvline(main, color="#BBBBBB", lw=0.7, ls=":", zorder=0)
        ax.tick_params(labelsize=5.6)
        if square:
            ax.set_box_aspect(1)
        tk = [a for a in (0.1, 0.2, 0.3, 0.4, 0.5) if lo <= a <= hi]
        ax.set_xticks(tk); ax.set_xticklabels([f"{a:g}" for a in tk])
    a1.plot([lo, hi], [lo, hi], color=ALPHA_RED, lw=0.8, ls="--", zorder=1)
    # diag: same range on both axes, so the promise risk = alpha runs corner to corner (45 degrees if square)
    if diag:
        a1.text(0.30 * hi, 0.30 * hi + 0.02 * hi, "promise: risk = α", color=ALPHA_RED, fontsize=5.4, ha="center",
                va="bottom", rotation=45, rotation_mode="anchor", transform_rotates_text=True)   # follows the line
    else:
        a1.text(hi - 0.07, hi - 0.03, "promise: risk = α", color=ALPHA_RED, fontsize=5.4, ha="right", va="bottom")
    a1.plot(alphas, risk, color=GEO_BLUE, lw=1.2, marker="o", ms=3, zorder=3)
    k = int(np.argmin(np.abs(alphas - main)))
    low = risk[k] < 0.1
    a1.annotate(f"{risk[k]:.2f}", (alphas[k], risk[k]), xytext=(5, -2) if low else (4, -3), textcoords="offset points",
                fontsize=5.4, color=GEO_BLUE, va="top", ha="left", fontweight="bold")
    a1.set_ylim(lo, hi) if diag else a1.set_ylim(0, hi + 0.06); a1.set_xticklabels([]); a1.set_ylabel(risk_label, fontsize=5.8)
    a2.plot(alphas, cost, color=GEO_BLUE, lw=1.2, marker="o", ms=3, zorder=3)
    a2.annotate(f"{cost[k]:,.2g}" if cost[k] < 10 else f"{cost[k]:,.0f}", (alphas[k], cost[k]), xytext=(4, 3),
                textcoords="offset points", fontsize=5.4, color=GEO_BLUE, va="bottom", fontweight="bold")
    if log_cost:
        a2.set_yscale("log")
        if cost_ticks is not None:
            a2.set_yticks(cost_ticks); a2.set_yticklabels([f"{t:g}" for t in cost_ticks])
        a2.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a2.set_ylabel(cost_label, fontsize=5.8); a2.set_xlabel("tolerance α (promised risk)", fontsize=5.8)
    a2.text(main, 1.0, f" main α = {main:g}", transform=a2.get_xaxis_transform(), fontsize=5.2, color="#777", va="top")
    for ax, t in ((a1, risk_title), (a2, cost_title)):
        if t:
            ax.set_title(t, fontsize=6.0, fontweight="bold", color="#222", pad=3)
    a1.tick_params(labelbottom=True); a1.set_xticklabels([f"{a:g}" for a in a1.get_xticks()])
    a2.set_xlabel("target risk α", fontsize=5.8)
    return a1, a2
