"""Publication style and cartographic helpers (Nature-style figures, editable SVG text, projected maps).

Conventions: 7 pt Arial, double-column width 183 mm, editable text in SVG/PDF, one projected CRS per map with a
graticule, scale bar, north arrow on local maps, locator inset and the CRS printed on the map.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 0.7,
                     "legend.frameon": False, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5})

DOUBLE, SINGLE = 7.2, 3.5   # inches (183 mm, 89 mm)
# roles: pooled (national) rule = neutral grey; regime rule = deep blue; red only for alpha, deferral and failure
C = {"pooled": "#767676", "regime": "#0F4D92", "alpha": "#B64342", "defer": "#B64342",
     "land": "#F4F2EC", "ocean": "#E3EDF5", "coast": "#8C8C8C", "border": "#A8A8A8", "water": "#C9DCEB"}
LOSS_BINS = [0, 0.05, 0.10, 0.20, 0.40, 1.0]
LOSS_COLS = ["#2166AC", "#92C5DE", "#F4A582", "#D6604D", "#B2182B"]
CONUS = ccrs.AlbersEqualArea(central_longitude=-96, central_latitude=23, standard_parallels=(29.5, 45.5))  # = EPSG 5070
CONUS_EXT = [-125, -66.5, 24, 50]


def loss_bins(alpha=0.10):
    """Class breaks: 0, alpha/2, alpha, then two classes above alpha, 1 (alpha = 0.1 keeps the published LOSS_BINS)."""
    if abs(alpha - 0.10) < 1e-9:
        return LOSS_BINS
    return [0, alpha / 2, alpha, alpha + (1 - alpha) / 4, alpha + (1 - alpha) / 2, 1.0]


def loss_cmap(alpha=0.10):
    """Discrete loss classes centred on alpha (blue below, red above)."""
    b = loss_bins(alpha)
    return ListedColormap(LOSS_COLS), BoundaryNorm(b, len(LOSS_COLS))


def save_pub(fig, out_dir, name):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("svg", {}), ("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"  wrote {out.name}/{name}.{{svg,pdf,png}}")


def label(ax, s, x=-0.04, y=1.02):
    ax.text(x, y + 0.04, s, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def mtitle(ax, s):
    ax.set_title(s, loc="left", pad=3, fontsize=6.8)


def place_top(fig, ax, top, ratio=1.0):
    """Move ax so its top edge is at figure fraction `top` (to align panel headers) and its height is `ratio` x its width."""
    fig.canvas.draw()
    p = ax.get_position()
    w_in, h_in = fig.get_size_inches()
    h = p.width * w_in / h_in * ratio
    ax.set_position([p.x0, top - h, p.width, h])


def place_span(fig, ax, top, bottom, left_limit=None, ratio=1.0):
    """Move ax to span [bottom, top] in figure fraction (level with a neighbouring panel), with width = height / ratio,
    keeping its right edge; prints a warning when it would reach left of `left_limit`."""
    fig.canvas.draw()
    p = ax.get_position()
    w_in, h_in = fig.get_size_inches()
    h = top - bottom
    w = h * h_in / w_in / ratio
    x0 = p.x1 - w
    if left_limit is not None and x0 < left_limit:
        print(f"  place_span: d would start at {x0:.3f} < {left_limit:.3f}; narrow the left block")
    ax.set_position([x0, bottom, w, h])


def align_grid(fig, a, b, c_axes, d):
    """Align a 2 x 2 panel layout: a (top left, may be a fixed-aspect map) sets the left column, b the right column.
    b takes a's height; the axes of c are rescaled horizontally to span exactly a's left and right edges; d takes b's
    left and right edges and c's top and bottom. Fixed-aspect axes in c are anchored to the north-west."""
    fig.canvas.draw()
    pa, pb = a.get_position(), b.get_position()
    b.set_position([pb.x0, pa.y0, pb.width, pa.height])
    ps = [x.get_position() for x in c_axes]
    cx0, cx1 = min(q.x0 for q in ps), max(q.x1 for q in ps)
    k = pa.width / (cx1 - cx0)
    for x, q in zip(c_axes, ps):
        if x.get_aspect() != "auto":
            x.set_anchor("NW")
        x.set_position([pa.x0 + (q.x0 - cx0) * k, q.y0, q.width * k, q.height])
    fig.canvas.draw()
    ps = [x.get_position() for x in c_axes]
    d.set_position([pb.x0, min(q.y0 for q in ps), pb.width, max(q.y1 for q in ps) - min(q.y0 for q in ps)])


def head(ax, letter, title, note=None, dx=24, lift=0):
    """Panel letter followed by its title (and an optional one-line summary below), starting dx points left of the axes
    and lift points above it."""
    pad = 4 + (9 if note else 0) + lift
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-dx, pad), textcoords="offset points", fontsize=8.5,
                fontweight="bold", ha="left", va="bottom")
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction", xytext=(-dx + 11, pad), textcoords="offset points", fontsize=7.0,
                fontweight="bold", color="#272727", ha="left", va="bottom")
    if note:
        ax.annotate(note, xy=(0, 1), xycoords="axes fraction", xytext=(-dx + 11, 4 + lift), textcoords="offset points",
                    fontsize=6.0, color="#4D4D4D", ha="left", va="bottom")


def basemap(ax, extent, scale="10m", states=True, rivers=False, lakes=True):
    ax.set_extent(extent, crs=ccrs.PlateCarree()); ax._rc_extent = list(extent)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor=C["ocean"], edgecolor="none", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=C["land"], edgecolor="none", zorder=0)
    if lakes:
        ax.add_feature(cfeature.LAKES.with_scale(scale), facecolor=C["water"], edgecolor="none", zorder=0.5)
    if rivers:
        ax.add_feature(cfeature.RIVERS.with_scale(scale), edgecolor=C["water"], linewidth=0.4, zorder=0.6)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor=C["coast"], linewidth=0.4, zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale(scale), edgecolor=C["border"], linewidth=0.4, zorder=1)
    if states:
        ax.add_feature(cfeature.STATES.with_scale(scale), edgecolor=C["border"], linewidth=0.25, zorder=1)
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_edgecolor("#4D4D4D")


def graticule(ax, xstep=None, ystep=None, size=5.5, ylim=None):
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#9A9A9A", alpha=0.6, linestyle="--", x_inline=False, y_inline=False)
    gl.top_labels = False; gl.right_labels = False; gl.rotate_labels = False
    if ylim is not None:
        gl.ylim = ylim
    gl.xlabel_style = {"size": size, "color": "#4D4D4D"}; gl.ylabel_style = {"size": size, "color": "#4D4D4D"}
    ext = getattr(ax, "_rc_extent", None) or ax.get_extent(crs=ccrs.PlateCarree())
    if xstep:
        gl.xlocator = mpl.ticker.FixedLocator(np.arange(np.ceil(ext[0] / xstep) * xstep, ext[1] + 1e-9, xstep))
    if ystep:
        gl.ylocator = mpl.ticker.FixedLocator(np.arange(np.ceil(ext[2] / ystep) * ystep, ext[3] + 1e-9, ystep))
    return gl


def scale_bar(ax, km=None, loc=(0.05, 0.06), color="#272727"):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim(); w = x1 - x0
    km = km or float(f"{w / 5 / 1000:.1g}"); L = km * 1000
    xs = x0 + loc[0] * w; ys = y0 + loc[1] * (y1 - y0); h = 0.006 * (y1 - y0)
    ax.plot([xs, xs + L], [ys, ys], color=color, lw=1.4, solid_capstyle="butt", zorder=10)
    ax.plot([xs, xs + L / 2], [ys, ys], color="white", lw=1.0, solid_capstyle="butt", zorder=11)
    ax.plot([xs, xs, xs + L, xs + L], [ys - h, ys + h, ys + h, ys - h], color=color, lw=0.6, zorder=12)
    ax.text(xs + L / 2, ys + 2.5 * h, f"{km:g} km", ha="center", va="bottom", fontsize=5.5, color=color, zorder=12)


def north_arrow(ax, loc=(0.95, 0.90)):
    ax.annotate("N", xy=(loc[0], loc[1] + 0.07), xytext=(loc[0], loc[1] - 0.02), xycoords="axes fraction", textcoords="axes fraction",
                ha="center", va="center", fontsize=6.5, fontweight="bold", color="#272727",
                arrowprops=dict(arrowstyle="-|>", color="#272727", lw=0.8, mutation_scale=8), zorder=12)


def locator(fig, ax_main, extent, wide, pos=(0.0, 0.72, 0.28, 0.28), states=False):
    bb = ax_main.get_position()
    ins = fig.add_axes([bb.x0 + pos[0] * bb.width, bb.y0 + pos[1] * bb.height, pos[2] * bb.width, pos[3] * bb.height],
                       projection=ccrs.PlateCarree())
    ins.set_extent(wide, crs=ccrs.PlateCarree())
    ins.add_feature(cfeature.OCEAN.with_scale("110m"), facecolor=C["ocean"], edgecolor="none")
    ins.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#E8E6E0", edgecolor="none")
    ins.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=C["coast"], linewidth=0.3)
    ins.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=C["border"], linewidth=0.3)
    if states:
        ins.add_feature(cfeature.STATES.with_scale("50m"), edgecolor=C["border"], linewidth=0.2)
    lon0, lon1, lat0, lat1 = extent
    ins.add_patch(mpl.patches.Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, transform=ccrs.PlateCarree(), facecolor="none",
                                        edgecolor="#B64342", lw=0.8))
    for sp in ins.spines.values():
        sp.set_linewidth(0.4)
    return ins


def crs_note(ax, text):
    ax.text(0.995, 0.005, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=4.8, color="#767676", zorder=12)


# ---- Global CRC (one threshold) vs RegimeCRC comparison figures ----
GLOBAL, REGIME = ("Global CRC (one threshold)", C["pooled"]), ("RegimeCRC (one threshold per region)", C["regime"])


def compare_layout(fig, top_ratio=1.25):
    """Two maps side by side (a Global CRC, b RegimeCRC) over a shared loss colour bar, and a bottom row for
    compare_panels. Returns (spec_a, spec_b, colour-bar axes, bottom-row spec)."""
    from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
    gs = GridSpec(2, 1, figure=fig, height_ratios=[top_ratio, 1.0], hspace=0.3)
    top = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0], height_ratios=[1, 0.035], hspace=0.22, wspace=0.08)
    cbs = GridSpecFromSubplotSpec(1, 3, subplot_spec=top[1, :], width_ratios=[0.3, 0.4, 0.3])
    return top[0, 0], top[0, 1], fig.add_subplot(cbs[1]), gs[1]


def loss_colorbar(fig, cax, label, alpha=0.10):
    cmap, norm = loss_cmap(alpha)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, orientation="horizontal", ticks=loss_bins(alpha))
    cb.ax.tick_params(labelsize=5.2, length=1.5); cb.outline.set_linewidth(0.4)
    cb.set_label(label, fontsize=5.6, labelpad=1)
    cb.ax.axvline(alpha, color="#272727", lw=0.9)
    return cb


def compare_panels(fig, spec, T, series, worst, alpha, cost_label, unit_label, sep=None, time_label="Year", legend_loc="upper right"):
    """Bottom row of a comparison figure.

    T: one row per reporting region, columns name, g_loss, g_lo, g_hi, r_loss, r_lo, r_hi, g_cost, r_cost, r_def
    (optional r_note: text shown instead of "<r_def> deferred"; optional p_loss, p_lo, p_hi, p_cost: the regional plug-in
    baseline (R1 C1), drawn as hollow regime-coloured markers).
    series: test units of the region `worst`, columns t, g, r (NaN = no unit), optional p (plug-in), optional bool
    `deferred` (RegimeCRC deferred that unit; default: r is NaN).
    c: mean loss by region with 95% intervals; d: unit losses over time in `worst`; e: cost by region.
    `sep` draws a gap after the first `sep` rows (e.g. biomes | states); `legend_loc` places the legend of c (None: no
    legend in c)."""
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    gs = GridSpecFromSubplotSpec(1, 3, subplot_spec=spec, width_ratios=[1.0, 1.2, 1.0], wspace=0.55)
    y = np.arange(len(T), dtype=float)
    if sep is not None:
        y = y + (y >= sep) * 0.6

    plug = "p_loss" in T

    def dots(ax, g, r, ci=None, p=None, pci=None):
        offs = (-0.25, 0.0) if plug else (-0.17, 0.17)
        for v, lohi, off, (lab, col) in ((g, None if ci is None else ci[0], offs[0], GLOBAL), (r, None if ci is None else ci[1], offs[1], REGIME)):
            if lohi is not None:
                ax.hlines(y + off, lohi[0], lohi[1], color=col, lw=0.8)
            ax.plot(v, y + off, "o", ms=3.0, color=col, label=lab.split(" (")[0], zorder=3)
        if plug and p is not None:
            if pci is not None:
                ax.hlines(y + 0.25, pci[0], pci[1], color=C["regime"], lw=0.6, ls=(0, (2, 1)))
            ax.plot(p, y + 0.25, "o", ms=3.0, mfc="white", mec=C["regime"], mew=0.8, label="Regional plug-in", zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(T.name); ax.set_ylim(y.max() + 0.6, -0.6)
        ax.tick_params(axis="y", length=0)
        if sep is not None:
            ax.axhline(sep - 0.2, color="#D0D0D0", lw=0.5)

    ax = fig.add_subplot(gs[0])
    dots(ax, T.g_loss, T.r_loss, ci=((T.g_lo, T.g_hi), (T.r_lo, T.r_hi)),
         p=T.p_loss if plug else None, pci=(T.p_lo, T.p_hi) if plug and "p_lo" in T else None)
    ax.axvline(alpha, color=C["alpha"], lw=0.7, ls="--")
    hi = [T.g_hi.max(), T.r_hi.max()] + ([T.p_hi.max()] if plug and "p_hi" in T else [])
    ax.set_xlim(0, max(0.3, float(np.nanmax(hi)) * 1.05))
    ax.set_xlabel(f"Mean loss, 95% interval\n({unit_label})")
    notes = T.r_note if "r_note" in T else [f"{int(k)} deferred" if k > 0 else "" for k in T.r_def]
    for yi, txt in zip(y, notes):
        if txt:
            ax.text(ax.get_xlim()[1], yi + 0.17, txt, ha="right", va="center", fontsize=4.8, color=C["defer"])
    if legend_loc:                                       # None: no legend in c (panel d carries the same entries)
        ax.legend(loc=legend_loc, fontsize=5.0, handletextpad=0.2, borderaxespad=0.2)
    mtitle(ax, "Loss by region (dashed: α)"); label(ax, "c", x=-0.3)

    ax = fig.add_subplot(gs[1])
    s = series.sort_values("t")
    og, ok = s.g.notna(), s.r.notna()
    dfr = s["deferred"].astype(bool) if "deferred" in s else ~ok
    ax.plot(s.t[og], s.g[og], color=C["pooled"], lw=0.8, marker="o", ms=2.6, label=GLOBAL[0].split(" (")[0])
    ax.plot(s.t[ok], s.r[ok], color=C["regime"], lw=0.8, marker="o", ms=2.6, label=REGIME[0].split(" (")[0])
    if "p" in s:
        op = s.p.notna()
        ax.plot(s.t[op], s.p[op], color=C["regime"], lw=0.6, ls=(0, (2, 1)), marker="o", ms=2.6, mfc="white", mew=0.7,
                label="Regional plug-in")
    if dfr.any():
        ax.scatter(s.t[dfr], np.zeros(dfr.sum()), marker="x", s=14, color=C["defer"], lw=0.8, zorder=4, clip_on=False,
                   label="RegimeCRC deferred")
    ax.axhline(alpha, color=C["alpha"], lw=0.7, ls="--")
    ax.set_ylim(0, max(0.3, float(np.nanmax([s.g.max(), s.r.max()] + ([s.p.max()] if "p" in s else []))) * 1.08))
    if np.issubdtype(np.asarray(s.t).dtype, np.datetime64) or hasattr(s.t.dtype, "tz"):
        import matplotlib.dates as mdates
        span = (s.t.max() - s.t.min()).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(1 if span <= 6 else 2 if span <= 10 else 4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True, nbins=6))
    ax.set_xlabel(time_label); ax.set_ylabel("Loss of the unit")
    ax.legend(loc="best", fontsize=5.0, handletextpad=0.3, borderaxespad=0.2, framealpha=0.85, frameon=True, edgecolor="none")
    mtitle(ax, f"{worst}, where Global CRC fails most"); label(ax, "d", x=-0.2)

    ax = fig.add_subplot(gs[2])
    dots(ax, T.g_cost, T.r_cost, p=T.p_cost if plug and "p_cost" in T else None)
    ax.set_xlim(0, float(np.nanmax([T.g_cost.max(), T.r_cost.max()] + ([T.p_cost.max()] if plug and "p_cost" in T else []))) * 1.12)
    ax.set_xlabel(cost_label)
    mtitle(ax, "Cost by region"); label(ax, "e", x=-0.3)
