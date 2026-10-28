"""Earthquake results figure (REAL data, alpha 0.1, events 2007-2024): a scored events as dots coloured by their share of
felt-report places above the issued intensity, one map per rule (x = deferred by GeoCRC); b per region: the loss, the
decision-aligned miss (places that reached MMI VI but were issued below VI), and the cost (area and people issued >= VI),
with the CEUS events that GeoCRC defers in their own row (R2-EQ1); open red ring = the region's mean loss over all its
scored events is significantly above alpha (one-sided t test, Holm across regions, per rule; R6 F1).
Inputs: ../eq_event_decisions.csv (eq_extract.py), ../units.csv (ring test).
House standard 2026-10-28: Aptos, 9 pt headings, 7 pt labels, 6.5 pt floor at 180 mm."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))   # runnable from any cwd
from eq_common import *

style()
t = decisions(); reg = regions()
SIG = above_alpha()                                                   # {(rule, region)} significantly above alpha
dfr = set(t[(t.rule == RULES[2]) & t.lam.isna()].event)
NLOSS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)
fig = plt.figure(figsize=(WIDTH_IN, 5.45))
G = fig.add_gridspec(2, 1, height_ratios=[0.86, 0.84], left=0.02, right=0.925, top=0.93, bottom=0.105, hspace=0.42)
gm = G[0].subgridspec(2, 4, width_ratios=[1, 1, 1, 0.055], height_ratios=[0.15, 1], wspace=0.04, hspace=0.04)
xy = gpd.GeoSeries(gpd.points_from_xy(t.ev_lon, t.ev_lat), crs=4326).to_crs(5070)
t["x"], t["y"] = xy.x.to_numpy(), xy.y.to_numpy()
for j, rule in enumerate(RULES):
    h = fig.add_subplot(gm[0, j]); h.axis("off")
    h.text(0.5, 0.0, rule.replace(" (", "\n("), ha="center", va="bottom", fontsize=BODY_PT, fontweight="bold",
           color=GEO_BLUE if j == 2 else "#333", transform=h.transAxes, linespacing=1.15)
    ax = fig.add_subplot(gm[1, j]); ax.set_axis_off()
    reg.plot(ax=ax, color="#F1F1EF", edgecolor="#BDBDBD", linewidth=0.5)
    d = t[t.rule == rule].sort_values("loss")
    ok = d[d.lam.notna()]
    ax.scatter(ok.x, ok.y, s=4 + (ok.mag - 4.4) ** 2 * 9, c=[DIV(NLOSS(v)) for v in ok.loss], edgecolors="#333",
               linewidths=0.3, zorder=3)
    nd = d[d.lam.isna()]
    ax.scatter(nd.x, nd.y, marker="x", s=24, color=HOLD, lw=1.0, zorder=4)
    if j == 2:
        ax.text(1.0, 1.0, f"x: {len(nd)} events deferred", transform=ax.transAxes, fontsize=SMALL_PT, color=HOLD,
                ha="right", va="top")                                 # above New England, clear of the outline
    for rn, xx in (("West", 0.28), ("CEUS", 0.70)):
        r_ = d[(d.region == rn) & d.lam.notna()]
        ax.text(xx, -0.02, f"{rn}: {r_.loss.mean():.2f}", transform=ax.transAxes, fontsize=BODY_PT, ha="center", va="top",
                color="#222", fontweight="bold")
cax = fig.add_subplot(gm[1, 3])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=NLOSS, cmap=DIV), cax=cax, extend="max")
cb.set_ticks([0, 0.05, 0.1, 0.3, 0.5, 0.7]); cb.ax.tick_params(labelsize=SMALL_PT, length=2)
cb.set_label(f"share of places above issued\n(α = {ALPHA})", fontsize=BODY_PT, linespacing=1.15)


def fhead(y, L, title):
    """Panel header in the style of Figures 1 and 2 (bold Aptos letter, regular Aptos title)."""
    from matplotlib.transforms import offset_copy
    fig.text(0.02, y, L, fontproperties=head_font(True), va="bottom")
    fig.text(0.02, y, title, fontproperties=head_font(False), va="bottom",
             transform=offset_copy(fig.transFigure, fig=fig, x=head_dx(), units="points"))


fhead(0.962, "a", "Each scored event, 2007–2024: share of felt-report places above the issued intensity")

# b: per-region dot plot
rows = [("West, 79 events", "West", (t.region == "West")),
        ("CEUS, 19 events\nGeoCRC certifies", "CEUS", (t.region == "CEUS") & ~t.event.isin(dfr)),
        ("CEUS, 4 events\nGeoCRC defers", "CEUS", (t.region == "CEUS") & t.event.isin(dfr))]
cols = [("loss", "places above issued", (0, 1.05), False),
        ("miss_vi", "places with MMI ≥ VI\nnot issued VI", (0, 1.05), False),
        ("area_vi_km2", "area issued ≥ VI\n(km² per event)", (8, 3e4), True),
        ("pop_vi", "people issued ≥ VI\n(per event)", (8, 1e6), True)]
gb = G[1].subgridspec(1, 5, width_ratios=[0.62, 1, 1, 1, 1], wspace=0.12)
lab = fig.add_subplot(gb[0]); lab.axis("off")
y = np.arange(len(rows))[::-1]
for (name, _, _), yy in zip(rows, y):
    lab.text(1.0, (yy + 0.5) / len(rows), name, transform=lab.transAxes, fontsize=BODY_PT, ha="right", va="center",
             fontweight="bold" if "defers" in name else None, linespacing=1.15)
for k, (col, title, lim, logx) in enumerate(cols):
    ax = fig.add_subplot(gb[k + 1])
    for (name, rn, m), yy in zip(rows, y):
        vals = {}
        for rule in RULES:
            v = t[m & (t.rule == rule)][col]
            vals[rule] = v.mean() if v.notna().any() else np.nan
        fin = [vals[r] for r in RULES[1:] if np.isfinite(vals[r])]
        if len(fin) == 2:
            ax.plot(fin, [yy, yy], color="#D5D5D5", lw=1.0, zorder=1)
        for rule in RULES:
            v = vals[rule]
            if np.isfinite(v):
                xv = max(v, lim[0] * 1.2) if logx else v
                ax.plot([xv], [yy], ls="", zorder=3, **RULE_MARK[KEY[rule]])
                if col == "loss" and (rule, rn) in SIG:                  # R6 F1: region significantly above alpha
                    ax.plot([xv], [yy], ms=7.5, zorder=4, clip_on=False, **RING)
            elif rule == RULES[2]:
                ax.text(np.sqrt(lim[0] * lim[1]) if logx else 0.5, yy + 0.30, "GeoCRC: deferred", fontsize=SMALL_PT,
                        color=HOLD, ha="center", va="center")
    for i in y[::2]:
        ax.axhspan(i - 0.5, i + 0.5, color="#F7F7F7", lw=0, zorder=0)
    if col == "loss":
        ax.axvline(ALPHA, color=ALPHA_RED, lw=0.8, ls="--", zorder=2)
        ax.text(ALPHA + 0.03, len(rows) - 0.46, f"α = {ALPHA}", color=ALPHA_RED, fontsize=SMALL_PT, va="top")
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.set_yticks([])
    if logx:
        ax.set_xscale("log"); ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        tk = [10, 100, 1000, 10000] if col == "area_vi_km2" else [10, 1000, 100000]
        ax.set_xticks(tk); ax.set_xticklabels(["10", "100", "1,000", "10⁴"] if col == "area_vi_km2" else ["10", "10³", "10⁵"])
    else:
        ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlim(*lim)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=BODY_PT, fontweight="bold", pad=3, linespacing=1.15)
fig.canvas.draw()
fhead(fig.axes[-1].get_position().y1 + 0.065, "b", "Per region: the promise, the inspection decision and its cost")
fig.legend([Line2D([], [], ls="", **RULE_MARK[KEY[r]]) for r in RULES] + [Line2D([], [], ms=7.5, **RING)],
           RULES + [RING_LABEL], loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3,
           columnspacing=1.2)

fig.savefig(OUT / "fig_earthquake-results.png", dpi=600); fig.savefig(OUT / "fig_earthquake-results.pdf", dpi=600)
print("significantly above alpha (Holm):", sorted(SIG))
for name, _, m in rows:
    print(name); print(t[m].groupby("rule")[["loss", "miss_vi", "area_vi_km2", "pop_vi"]].mean().round(3).to_string())
