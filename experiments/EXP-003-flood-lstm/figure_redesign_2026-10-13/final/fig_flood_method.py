"""Flood method figure: a regions and their m (real); b choosing m from earlier years; c one evening, same forecast,
three rules; d the price of each alpha (real).
b and c use the extracts EXP-003/fig_extract_curves.csv and fig_extract_example.csv when they exist (to be exported
separately); otherwise b shows the current panel as a raster and c uses illustrative values (marked on the panel)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from common import *
OUT, EXP, SHP, CUR = paths()
sys.path.insert(0, os.path.join(EXP, "..", "..", "src"))
from paperfigs.figstyle import price_panel, head_font, head_dx, HEAD_PT, BODY_PT, SMALL_PT
HS = HEAD_PT                             # printed at full width (180 mm), so sizes are literal (house standard 2026-10-28)
style()
u, sw, h = load(EXP, SHP)
study = h[h.region.isin(u.region.unique())]
# region identity colours: equal OKLCH lightness and chroma (L 0.6-0.65, C 0.13-0.14), checked with the palette validator
SHOW = {"7030049270": ("Rio Grande", "#C37A29"), "7030047060": ("Mississippi-Missouri", "#A262B6"),
        "7030073620": ("Great Basin", "#18A67B")}
KNOWN, LATER, GREY = "#1A1A1A", "#9E9E9E", "#9A9A9A"
ZONE, ZONE_TXT, OKC, BAD = "#F6D5D2", "#A33A32", "#1B7F4B", "#B3261E"
mreg = u[(u.scheme == "RegimeCRC (HydroBASINS)") & (u.alpha == ALPHA) & (u.wy == YEAR)].set_index("region").m
mnat = float(u[(u.scheme == "Global CRC") & (u.alpha == ALPHA) & (u.wy == YEAR)].m.iloc[0])
CURVES, EXAMPLE = f"{EXP}/fig_extract_curves.csv", f"{EXP}/fig_extract_example.csv"

fig = plt.figure(figsize=(7.09, 7.2))
G = fig.add_gridspec(2, 1, height_ratios=[0.74, 1.14], left=0.02, right=0.985, top=0.945, bottom=0.05, hspace=0.28)
r1 = G[0].subgridspec(1, 2, width_ratios=[0.8, 1.2], wspace=0.08)
r2 = G[1].subgridspec(1, 2, width_ratios=[1.5, 0.85], wspace=0.10)


HEADS = {}


def head(ax, L, title, sub=None, y=1.0, dy=0.075, x=0.0):
    """Panel letter (bold Aptos), title (regular Aptos, as in Figures 1 and 2) and subtitle; kept in HEADS so rows can
    share a baseline."""
    from matplotlib.transforms import offset_copy
    t0 = ax.text(x, y, L, transform=ax.transAxes, fontproperties=head_font(True, HS), va="bottom")
    tt = ax.text(x, y, title, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(HS), units="points"),
                 fontproperties=head_font(False, HS), va="bottom")
    ts = ax.text(x, y - dy, sub, transform=offset_copy(ax.transAxes, fig=fig, x=head_dx(HS), units="points"), fontsize=SMALL_PT,
                 color="#555", va="top", linespacing=1.3) if sub else None   # multi-line subtitles hang downwards
    HEADS[L] = (ax, x, (t0, tt, ts))


def share_baseline(*letters, sub_gap=9.0):
    """Put the headers of the given panels on one baseline (the highest of them), subtitle sub_gap points below."""
    from matplotlib.transforms import offset_copy, blended_transform_factory as bt
    fig.canvas.draw()
    ys = [HEADS[L][2][0].get_window_extent().y0 for L in letters]
    top = fig.transFigure.inverted().transform((0, max(ys)))[1]
    for L in letters:
        ax, x, (t0, tt, ts) = HEADS[L]
        tr = bt(ax.transAxes, fig.transFigure)
        t0.set_transform(tr); t0.set_position((x, top))
        tt.set_transform(offset_copy(tr, fig=fig, x=head_dx(HS), units="points")); tt.set_position((x, top))
        if ts is not None:
            ts.set_transform(offset_copy(tr, fig=fig, x=head_dx(HS), y=-sub_gap + 6.5, units="points")); ts.set_position((x, top))


# ---------------- a: regions and the m each uses (real) ----------------
ax = fig.add_subplot(r1[0]); basemap(ax, h, study)
d = study.merge(mreg.rename("m").reset_index(), on="region")
cm = mpl.colors.LinearSegmentedColormap.from_list("m", ["#DCE6F2", "#0B3C78"]); nm = mpl.colors.Normalize(0.2, 0.95)
d.plot(ax=ax, column="m", cmap=cm, norm=nm, edgecolor="white", linewidth=0.5)
import matplotlib.patheffects as pe
LAB = {"7030049270": (-650e3, -150e3), "7030047060": (0, 0), "7030073620": (-700e3, 250e3)}   # label offsets (m)
for reg, (name, col) in SHOW.items():                       # outlined in the region colour of b, and named
    d[d.region == reg].boundary.plot(ax=ax, color=col, linewidth=1.3)
    c_ = d[d.region == reg].geometry.iloc[0].representative_point(); dx, dy = LAB[reg]
    ax.text(c_.x + dx, c_.y + dy, name, fontsize=SMALL_PT, fontweight="bold", color="#222", ha="center", va="center", zorder=6,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])
head(ax, "a", "17 regions, each with its own λ", y=1.07)   # explanations live in the caption
cax = ax.inset_axes([0.55, -0.10, 0.40, 0.03])
cb = fig.colorbar(mpl.cm.ScalarMappable(norm=nm, cmap=cm), cax=cax, orientation="horizontal")
cb.ax.tick_params(labelsize=SMALL_PT, length=2); cb.set_ticks([0.25, 0.5, 0.75]); cb.ax.minorticks_off()
cb.ax.axvline(mnat, color=BAD, lw=1.2)
cb.ax.text(0.0, 1.7, "λ (smaller = more alerts)", fontsize=BODY_PT, va="bottom", transform=cb.ax.transAxes)
# note under the tick labels (offset in points, so it clears them at any size); no ▲ glyph: Aptos has none
cb.ax.annotate(f"standard CRC: λ = {mnat:.2f}", xy=(mnat, 0), xycoords=cb.ax.get_xaxis_transform(), xytext=(0, -13.5),
               textcoords="offset points", color=BAD, fontsize=SMALL_PT, ha="center", va="top")

# ---------------- b: choosing m from earlier years ----------------
if os.path.exists(CURVES):
    cv = pd.read_csv(CURVES, dtype={"region": str})
    gb = r1[1].subgridspec(1, 3, wspace=0.12)
    axs = [fig.add_subplot(gb[i]) for i in range(3)]
    for i, (reg, (name, col)) in enumerate(SHOW.items()):
        a = axs[i]; past = cv[(cv.region == reg) & (cv.wy < YEAR) & (cv.wy >= 1998)]
        for _, g in past.groupby("wy"):
            a.plot(g.m, g.loss, color=col, lw=0.4, alpha=0.35, drawstyle="steps-post")
        n = past.wy.nunique()
        corr = past.groupby("m").loss.sum().add(1).div(n + 1)
        a.plot(corr.index, corr.values, color=col, lw=1.6, drawstyle="steps-post")
        a.axhline(ALPHA, color=ALPHA_RED, lw=0.7, ls="--")
        a.axvline(mnat, color="#777", lw=0.8, ls=":")
        mr = mreg[reg]; a.scatter([mr], [ALPHA], s=14, color=col, zorder=5)
        a.text(mr, ALPHA + 0.04, f"λ = {mr:.2f}", color=col, fontsize=SMALL_PT, ha="center", fontweight="bold", zorder=6,
               bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
        a.set_xscale("log"); a.set_xlim(0.1, 2); a.set_ylim(0, 1)
        a.set_xticks([0.1, 0.3, 1]); a.set_xticklabels(["0.1", "0.3", "1"]); a.tick_params(labelsize=SMALL_PT)
        a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        a.set_title(name, fontsize=BODY_PT, color=col, fontweight="bold", pad=2, loc="left")
        if i:
            a.set_yticklabels([])
        else:
            a.set_ylabel("share of floods not warned", fontsize=BODY_PT)
    axs[1].set_xlabel("alert multiplier λ   (← more alerts  |  fewer alerts →)", fontsize=BODY_PT)
    axs[2].text(mnat * 0.95, 0.95, f"standard CRC\nλ = {mnat:.2f}", fontsize=SMALL_PT, color="#666", va="top", ha="right",
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    head(axs[0], "b", "Choosing λ from the region's earlier years", y=1.08)
else:
    bb = fig.add_subplot(r1[1]); bb.axis("off")
    bb.imshow(Image.open(CUR).crop((1080, 100, 1888, 760)))
    head(bb, "b", "Choosing λ from the region's earlier years",
         "PLACEHOLDER: current panel; to be redrawn from fig_extract_curves.csv", y=1.07, dy=0.065)

# ---------------- c: one evening, same forecast, three rules ----------------
if os.path.exists(EXAMPLE):
    ex = pd.read_csv(EXAMPLE)
    dd = ex.offset.to_numpy(); q = (ex.q_obs / ex.q2.iloc[0]).to_numpy()
    fc = float(ex.fc.iloc[0] / ex.q2.iloc[0]); q2p = float(ex.q2p.iloc[0] / ex.q2.iloc[0])
    m_reg, m_nat = float(ex.m_reg.iloc[0]), float(ex.m_nat.iloc[0])
    sub = None
else:
    dd = np.arange(-3, 4); q = np.array([0.05, 0.05, 0.06, 0.15, 0.6, 2.4, 1.1]); fc, q2p = 0.29, 0.80
    m_reg, m_nat = float(mreg["7030049270"]), mnat
    sub = "PLACEHOLDER: illustrative values; real Rio Grande flood from fig_extract_example.csv"
GMAX = max(2.6, np.nanmax(q[dd >= 1]) * 1.08)
obs = np.nanmax(q[(dd >= 1) & (dd <= 3)])
rules = [(RULES[0], 1.0, False), (RULES[1], m_nat, False), (RULES[2], m_reg, True)]
gc = r2[0].subgridspec(5, 3, width_ratios=[1.25, 1.3, 0.5], height_ratios=[0.12, 1.7, 1, 1, 1], wspace=0.10,
                       hspace=0.62)
hc = fig.add_subplot(gc[0, :]); hc.axis("off")
head(hc, "c", "One evening, same forecast, three rules", sub, y=0.13, dy=0.5)
k = fig.add_subplot(gc[1, 0]); k.axis("off")
items = [(Line2D([], [], marker="o", ls="", mfc="white", mec=KNOWN, mew=1.0, ms=4.5), "LSTM forecast, next 3 days"),
         (Line2D([], [], marker="D", ls="", color=KNOWN, ms=3.5), "observed, next 3 days"),
         (Line2D([], [], marker="|", ls="", color="#333", ms=8, mew=1.5), "alert level of the rule"),
         (Rectangle((0, 0), 1, 1, color=ZONE), "flood")]
k.legend([i[0] for i in items], [i[1] for i in items], loc="upper left", fontsize=BODY_PT, handlelength=1.1,
         borderaxespad=0, labelspacing=0.3, bbox_to_anchor=(0, 1.0))
ax = fig.add_subplot(gc[1, 1])
ax.add_patch(Rectangle((0, 1), 3.6, 50, color=ZONE, lw=0, zorder=0))
ax.axhline(1, color=ZONE_TXT, lw=0.7, zorder=1)                        # flow = flood level (observed 2-year flow)
ax.text(-3.1, 1.05, "flood level", color=ZONE_TXT, fontsize=SMALL_PT, va="bottom")
ax.plot(dd[dd <= 0], q[dd <= 0], color=KNOWN, lw=1.1, zorder=3); ax.plot(dd[dd >= 0], q[dd >= 0], color=LATER, lw=1.0)
ax.axvline(0, color="#555", lw=0.6); ax.set_xlim(-3.2, 3.6); ax.set_ylim(0, GMAX * 1.05); ax.set_yticks([])
ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["t", "+1", "+2", "+3"]); ax.tick_params(labelsize=SMALL_PT)
ax.set_title("observed flow", fontsize=BODY_PT, loc="left", pad=1.5, fontweight="bold")
ax.text(-0.1, GMAX * 0.95, "decide\nhere", fontsize=SMALL_PT, ha="right", va="top")
oh = fig.add_subplot(gc[1, 2]); oh.axis("off")
oh.text(0.0, 0.0, "outcome", fontsize=BODY_PT, fontweight="bold", color="#444", transform=oh.transAxes)
fday = int(dd[(dd >= 1) & (q >= 1)][0]) if ((dd >= 1) & (q >= 1)).any() else None
# The rule rows use the rule's own scale, flow / the model's 2-year flow, so each tick sits exactly at its lambda;
# the flood zone (observed flow >= the gauge's observed 2-year flow) then starts at 1 / q2p.
fc_r, obs_r, flood_r, XMAX = fc / q2p, obs / q2p, 1 / q2p, GMAX / q2p
for r, (name, m, geo) in enumerate(rules, start=1):
    alert = fc_r >= m
    assert alert == (fc >= m * q2p)                          # same decision as the rule in raw units
    g = fig.add_subplot(gc[r + 1, 0]); g.set_xlim(0, XMAX); g.set_ylim(-1, 1)
    g.add_patch(Rectangle((flood_r, -0.45), XMAX - flood_r, 0.9, color=ZONE, lw=0, zorder=0))
    g.hlines(0, 0, XMAX, color="#D0D0D0", lw=2.0, zorder=1); g.vlines(m, -0.7, 0.7, color="#333", lw=1.4, zorder=3)
    # open circle = forecast, filled diamond = observed
    g.scatter([fc_r], [0], s=18, facecolor="white", edgecolor=KNOWN, linewidth=1.0, zorder=5)
    g.scatter([obs_r], [0], s=11, marker="D", color=KNOWN, zorder=5)
    g.set_yticks([]); g.spines["left"].set_visible(False); g.set_xticks([t for t in (0, 1, 2, 3) if t <= XMAX])
    g.tick_params(axis="x", labelsize=SMALL_PT, length=2)
    if r < 3:
        g.set_xticklabels([])
    else:
        g.set_xlabel("flow ÷ model's 2-year flow", fontsize=BODY_PT, labelpad=1)
    g.set_title(name if m == 1 else f"{name}, λ = {m:.2f}", fontsize=BODY_PT, loc="left", pad=1.5, fontweight="bold",
                color=GEO_BLUE if geo else "#444")
    a = fig.add_subplot(gc[r + 1, 1], sharex=ax); a.set_ylim(0, 1); a.set_yticks([]); a.spines["left"].set_visible(False)
    if alert:
        a.add_patch(Rectangle((0, 0.2), 3, 0.6, color=GEO_BLUE, lw=0, zorder=1))
        a.text(1.35, 0.5, "ALERT", color="white", fontsize=BODY_PT, fontweight="bold", va="center")
    else:
        a.text(1.35, 0.5, "no alert", color=GREY, fontsize=BODY_PT, va="center")
    if fday is not None:
        a.scatter([fday], [0.5], s=18, marker="v", color=ZONE_TXT, zorder=3, edgecolor="white", linewidth=0.5)
        if r == 1:
            a.text(fday, 0.9, "flood", color=ZONE_TXT, fontsize=SMALL_PT, ha="center", va="bottom")
    a.axvline(0, color="#555", lw=0.6); a.tick_params(axis="x", labelbottom=(r == 3), labelsize=SMALL_PT)
    hit = fday is not None
    o = fig.add_subplot(gc[r + 1, 2]); o.axis("off")
    txt = ("warned ✓" if alert else "missed ×") if hit else ("false alarm" if alert else "quiet")
    o.text(0.0, 0.5, txt, color=OKC if (alert and hit) else BAD, fontsize=BODY_PT, fontweight="bold", va="center",
           transform=o.transAxes)

# ---------------- d: the price of each alpha (real; alpha on x; two square panels) ----------------
pr = sw[sw.scheme == "RegimeCRC"].groupby("alpha").agg(miss=("mean_loss", "mean"), days=("cost", "mean"))
pr = pr[pr.index >= 0.1]
gd = r2[1].subgridspec(2, 1, height_ratios=[0.15, 5.0], hspace=0.10)   # header row as in c, then two square panels
hd = fig.add_subplot(gd[0]); hd.axis("off")
a1, a2 = price_panel(fig, gd[1], pr.index, pr.miss, pr.days, ALPHA, "share of floods\nnot warned", "days on alert\nper basin-year",
                     cost_ticks=[10, 30, 100], risk_title="Delivered risk (all regions)", cost_title="Cost (all regions)")   # R6 F3: the text's terms
head(hd, "d", "The price of each tolerance α", y=0.5)
share_baseline("a", "b"); share_baseline("c", "d")


def align_letters(content, columns):
    """Put each panel letter (and its title) at the left edge of the panel's content, tick labels included;
    letters in the same column share the leftmost of those edges."""
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    left = {L: min(a.get_tightbbox(r).x0 for a in axs) for L, axs in content.items()}
    for col in columns:
        m = min(left[L] for L in col)
        for L in col:
            left[L] = m
    for L, xd in left.items():
        ax, _, texts = HEADS[L]
        xa = ax.transAxes.inverted().transform((xd, 0))[0]
        for tx in texts:
            if tx is not None:
                tx.set_x(xa)


align_letters({"a": [HEADS["a"][0]], "b": [HEADS["b"][0]], "c": [hc], "d": [a1, a2]}, [("a", "c")])
fig.savefig(f"{OUT}/fig_flood-method.png", dpi=300); fig.savefig(f"{OUT}/fig_flood-method.pdf")
