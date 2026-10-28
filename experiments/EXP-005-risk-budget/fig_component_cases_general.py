"""Figure 1 components: the wildfire and earthquake cases as full-width rows in the style of the flood rows: case card (REAL
thumbnail of one region and the GeoAI model) -> the risk to control -> GeoCRC (one level per region) -> act or defer.
Risk chips: the filled chip is the risk evaluated in the paper; the dashed chips are other risks the same procedure could control
(illustrative, not evaluated).
  c9_case_wildfire (EXP-004), the Redding area, Northern California (90 km x 90 km): USGS 3DEP hillshade (data/MANIFEST D004b)
    with all FPA-FOD fires 2015-2024 (large fires >= 100 acres sized by area), the Carr fire filled, Redding a square; XGBoost classifier; alpha = 0.25; share of large fires missed under GeoCRC vs Standard (one national) CRC;
    no area deferred in 2015-2024.
  c10_case_earthquake (EXP-001), the 2016 Pawnee M5.8 event, Oklahoma: DYFI 1 km felt-report boxes between Pawnee and Tulsa
    (grey scale: community intensity, darker = stronger), epicentre star, cities as squares; California IPE used nationwide; alpha = 0.1; share of places above the issued intensity; 4 early CEUS events deferred.
Icon: brain = 'Brain' by Cuputo, Noun Project (icons/brain.svg; credit in the caption). Type follows the AAG guidelines.
Output: components/c9_case_wildfire.*, components/c10_case_earthquake.* (svg, pdf, tiff, png). Run with PYTHONPATH=../../src."""
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.patheffects
from matplotlib.patches import FancyBboxPatch, Rectangle, PathPatch, Polygon
from matplotlib.path import Path as MPath
from regimecrc.figstyle import REGION_COLS

HERE = Path(__file__).resolve().parent
E1, E4 = HERE.parent / "EXP-001-earthquake-ipe", HERE.parent / "EXP-004-fpa-fod"
DATA = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
ROOT = HERE.parents[1]
INK, MUTED, FRAME, HOLD = "#1A1A1A", "#555555", "#9A9A9A", "#6B6B6B"
GEO, GEO_FILL = "#1F4E99", "#E3ECF6"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8.0,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
W, H = 180.0, 45.0


def svg_path(file):
    """All <path> elements of a simple SVG icon as one matplotlib Path (y up), normalised to unit height."""
    txt = Path(file).read_text(); verts, codes = [], []
    for d in re.findall(r'<path[^>]*?\sd="([^"]+)"', txt):
        tok = re.findall(r"[MmLlHhVvCcSsQqZz]|-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?", d)
        i, cmd, cur, start, lastc = 0, None, np.zeros(2), np.zeros(2), None
        while i < len(tok):
            if re.match(r"[A-Za-z]", tok[i]):
                cmd = tok[i]; i += 1
                if cmd in "Zz":
                    verts.append(start.copy()); codes.append(MPath.CLOSEPOLY); cur = start.copy(); lastc = None; continue
            rel, c = cmd.islower(), cmd.upper()
            take = lambda k: np.array([float(t) for t in tok[i:i + k]])
            if c == "M":
                p = take(2) + (cur if rel else 0); i += 2; verts.append(p); codes.append(MPath.MOVETO); cur = start = p; lastc = None
                cmd = "l" if rel else "L"
            elif c == "L":
                p = take(2) + (cur if rel else 0); i += 2; verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c in "HV":
                v = float(tok[i]); i += 1; p = cur.copy(); k = 0 if c == "H" else 1; p[k] = v + (cur[k] if rel else 0)
                verts.append(p); codes.append(MPath.LINETO); cur = p; lastc = None
            elif c == "C":
                a = take(6).reshape(3, 2) + (cur if rel else 0); i += 6; verts += list(a); codes += [MPath.CURVE4] * 3
                lastc = a[1]; cur = a[2]
            elif c == "S":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4
                c1 = 2 * cur - lastc if lastc is not None else cur.copy()
                verts += [c1, a[0], a[1]]; codes += [MPath.CURVE4] * 3; lastc = a[0]; cur = a[1]
            elif c == "Q":
                a = take(4).reshape(2, 2) + (cur if rel else 0); i += 4; verts += [a[0], a[1]]; codes += [MPath.CURVE3] * 2
                lastc = None; cur = a[1]
    v = np.array(verts) * [1, -1]; lo, hi = v.min(0), v.max(0)
    return MPath((v - lo) / (hi - lo)[1], codes), (hi - lo)[0] / (hi - lo)[1]


BRAIN = svg_path(HERE / "icons" / "brain.svg")


def panel(name, title, thumb, data_label, model, risks, act, defer):
    """One case as a full-width row in the style of the flood rows: case card -> the risk to control -> GeoCRC -> act / defer.
    risks: list of (text, used); the used one is the risk evaluated in the paper, the others are other choices (not evaluated)."""
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    rbox = lambda x0, y0, w, h, r=2.2, **kw: ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", **kw))

    def arrow(x0, x1, y):
        ax.plot([x0, x1 - 2.2], [y, y], color=INK, lw=2.6, solid_capstyle="butt")
        ax.add_patch(Polygon([(x1 - 2.4, y + 1.8), (x1, y), (x1 - 2.4, y - 1.8)], fc=INK, ec="none"))

    # case card: the case, its data (REAL thumbnail) and its GeoAI model
    rbox(1, 1.5, 30, 42, fc="white", ec=FRAME, lw=1.2)
    ax.text(16, 41.0, title, fontsize=9.5, fontweight="bold", ha="center", va="center", color=INK)
    th = fig.add_axes([2.5 / W, 16.5 / H, 27 / W, 22.5 / H]); thumb(th); th.set_aspect("equal"); th.axis("off")
    ax.text(16, 15.6, data_label, fontsize=7.5, ha="center", va="top", color=INK, linespacing=1.05)
    ax.add_patch(plt.Circle((8, 5.0), 3.2, fc="#EDEDED", ec="none"))
    pth, asp = BRAIN; hh = 4.0
    ax.add_patch(PathPatch(MPath(pth.vertices * hh + [8 - asp * hh / 2, 5.0 - hh / 2], pth.codes), fc=INK, ec="none"))
    ax.text(12.6, 5.0, model, fontsize=7.5, ha="left", va="center", color=INK, linespacing=1.05)
    arrow(33, 40, 22.5)

    # the risk to control (one is evaluated here; the others are other choices)
    ax.text(62, 40.2, "Risk to control", fontsize=9.5, ha="center", va="center", color=INK)
    for k, (txt, used) in enumerate(risks):
        y0 = 29.0 - k * 9.0
        rbox(42, y0, 40, 7.0, r=1.6, fc=GEO_FILL if used else "white", ec=GEO if used else FRAME, lw=1.2 if used else 0.8,
             ls="-" if used else (0, (3, 2)))
        ax.text(62, y0 + 3.5, txt, fontsize=7.5, ha="center", va="center", color=GEO if used else MUTED,
                fontweight="bold" if used else None)
    ax.text(62, 5.6, "filled: evaluated here; dashed: other risks", fontsize=6.8, ha="center", va="center", color=MUTED)
    arrow(84, 91, 22.5)

    # GeoCRC: one decision level per region
    rbox(93, 9, 23, 27, fc=GEO_FILL, ec=GEO, lw=1.4)
    ax.text(104.5, 32.2, "GeoCRC", fontsize=9.5, ha="center", va="center", color=INK)
    for k, (col, lev) in enumerate(zip(REGION_COLS, (0.35, 0.75, 0.55))):
        x0 = 96 + k * 6.0
        ax.add_patch(Rectangle((x0, 16.5), 4.6, 11, fc="white", ec=col, lw=1.0))
        ax.plot([x0 - 0.5, x0 + 5.1], [16.5 + 11 * lev] * 2, color=col, lw=1.5, solid_capstyle="butt")
    ax.text(104.5, 12.4, "a level per region", fontsize=7.0, ha="center", va="center", color=INK)

    # branches: act or defer
    for (y_to, col) in ((34.0, GEO), (12.0, HOLD)):
        ax.plot([116, 120, 120, 123.3], [22.5, 22.5, y_to, y_to], color=col, lw=2.6, solid_joinstyle="miter",
                solid_capstyle="butt")
        ax.add_patch(Polygon([(123.1, y_to + 1.8), (125.5, y_to), (123.1, y_to - 1.8)], fc=col, ec="none"))
    ax.text(119.3, 36.5, "enough\nhistory", fontsize=6.8, ha="right", va="bottom", color=GEO, linespacing=1.0)
    ax.text(119.3, 8.5, "too little\nhistory", fontsize=6.8, ha="right", va="top", color=HOLD, linespacing=1.0)
    rbox(127, 24.5, 52, 19, fc="white", ec=GEO, lw=1.4)
    ax.text(153, 39.8, act[0], fontsize=8.8, fontweight="bold", ha="center", va="center", color=GEO)
    ax.text(153, 30.6, act[1], fontsize=7.5, ha="center", va="center", color=INK, linespacing=1.15)
    rbox(127, 1.5, 52, 19, fc="white", ec=HOLD, lw=1.4)
    ax.add_patch(FancyBboxPatch((129.5, 13.8), 5.5, 4.2, boxstyle="round,pad=0,rounding_size=0.8", fc="white", ec=HOLD, lw=0.8,
                                hatch="////"))
    ax.text(137, 15.9, defer[0], fontsize=8.8, fontweight="bold", ha="left", va="center", color=HOLD)
    ax.text(153, 7.4, defer[1], fontsize=7.5, ha="center", va="center", color=INK, linespacing=1.15)
    out = HERE / "components"
    for ext in ("svg", "pdf"):
        fig.savefig(out / f"{name}.{ext}", transparent=True)
    fig.savefig(out / f"{name}.tiff", dpi=600, transparent=True, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / f"{name}.png", dpi=300, transparent=True)
    plt.close(fig)
    print(name, f"{W:.0f} x {H:.0f} mm")


# ---------------- wildfire: the Redding area, Northern California (the Carr fire of the method figure) ----------------
sys.path.insert(0, str(E4 / "figure_redesign"))
import fire_common as FC
import rasterio
from matplotlib.colors import LightSource
FK = "ONCC"
fu = FC.units(); fmean = lambda s: fu[fu.scheme == s].groupby("gacc").loss.mean()[FK]
f_geo, f_nat = fmean("RegimeCRC (GACC)"), fmean("Global CRC")
dem = rasterio.open(DATA / "fpa_fod" / "dem" / "redding_3dep_90m.tif")      # USGS 3DEP, 90 m (MANIFEST D004b)
Z = dem.read(1); BX = dem.bounds
f = pd.read_parquet(DATA / "fpa_fod" / "fod_features.parquet", columns=["FIRE_YEAR", "LATITUDE", "LONGITUDE", "FIRE_SIZE", "large100"])
f = f[(f.FIRE_YEAR >= 2015) & f.LATITUDE.between(40.1, 41.3) & f.LONGITUDE.between(-123.3, -122.0)]
fp = gpd.GeoSeries(gpd.points_from_xy(f.LONGITUDE, f.LATITUDE), crs=4326).to_crs(5070)
inb = (fp.x.between(BX.left, BX.right) & fp.y.between(BX.bottom, BX.top)).to_numpy(); f, fp = f[inb], fp[inb]
ex = pd.read_csv(E4 / "figure_redesign" / "fig_extract_example.csv").iloc[0]
cx, cy = gpd.GeoSeries(gpd.points_from_xy([ex.lon], [ex.lat]), crs=4326).to_crs(5070).iloc[0].coords[0]
rx_, ry_ = gpd.GeoSeries(gpd.points_from_xy([-122.39], [40.59]), crs=4326).to_crs(5070).iloc[0].coords[0]   # Redding


BASIN, BASIN_EDGE, LAND = "#F4F5F1", "#B9C2AE", "#E4EBDC"            # the palette of c1_pecos_basin
TOWN, HALO = "#5B4A3B", [mpl.patheffects.withStroke(linewidth=2.0, foreground="white")]


def soft_blob(xs, ys, grow, shrink):
    """A soft, rounded area around a set of points (the conceptual 'basin' of c1_pecos_basin)."""
    from shapely.geometry import MultiPoint
    return MultiPoint(list(zip(xs, ys))).convex_hull.buffer(grow, quad_segs=24).buffer(-shrink, quad_segs=24)


def scale_bar(a, x0, y0, km, h):
    """Segmented black-white scale bar as in c1_pecos_basin."""
    for k_, (u_, v_) in enumerate(((0, km / 4), (km / 4, km / 2), (km / 2, km))):
        a.add_patch(Rectangle((x0 + u_ * 1e3, y0), (v_ - u_) * 1e3, h, fc=INK if k_ != 1 else "white", ec=INK, lw=0.4, zorder=8))
    a.text(x0 + km * 1e3 / 2, y0 + h * 1.8, f"{km:g} km", fontsize=6.5, ha="center", va="bottom", color=INK)


from shapely.geometry import box as sbox
FBLOB = sbox(BX.left, BX.bottom, BX.right, BX.top).buffer(-14e3).buffer(12e3, quad_segs=24)   # soft rounded frame


def fire_thumb(a):
    gpd.GeoSeries([FBLOB]).plot(ax=a, color=BASIN, edgecolor=BASIN_EDGE, linewidth=0.6, zorder=0)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(Z, vert_exag=2.0, dx=90, dy=90)
    im = a.imshow(hs, cmap=mpl.colors.LinearSegmentedColormap.from_list("t", ["#B9C2AE", "#F4F5F1"]), vmin=0.2, vmax=1.0,
                  extent=(BX.left, BX.right, BX.bottom, BX.top), interpolation="bilinear", alpha=0.75, zorder=1)
    im.set_clip_path(mpl.patches.PathPatch(MPath(np.asarray(FBLOB.exterior.coords)), transform=a.transData))
    big = f.large100.to_numpy() == 1
    clipf = lambda art: art.set_clip_path(mpl.patches.PathPatch(MPath(np.asarray(FBLOB.exterior.coords)), transform=a.transData))
    clipf(a.scatter(fp.x[~big], fp.y[~big], s=0.6, color="#B2282B", lw=0, alpha=0.6, zorder=3))
    clipf(a.scatter(fp.x[big], fp.y[big], s=6, facecolor="white", edgecolor="#B2282B", lw=0.7, zorder=4))   # large fires: open
    a.plot(cx, cy, marker="o", ms=4.6, mfc=INK, mec=INK, mew=0.8, zorder=6)                        # the Carr fire: filled
    a.text(cx - 3000, cy + 3000, "Carr fire", fontsize=7, color=INK, fontweight="bold", ha="right", va="bottom", path_effects=HALO,
           zorder=7)
    a.plot(rx_, ry_, marker="s", ms=3.2, mfc=TOWN, mec="white", mew=0.4, zorder=6)
    a.text(rx_ + 3000, ry_ - 2500, "Redding", fontsize=6.5, color=TOWN, fontstyle="italic", va="top", path_effects=HALO, zorder=7)
    scale_bar(a, BX.left + 3000, BX.bottom + 3000, 20, 1300)
    a.set_xlim(BX.left, BX.right); a.set_ylim(BX.bottom, BX.top)


panel("c9_case_wildfire", "Wildfire", fire_thumb, f"Redding, N. California\n{len(f):,} fires, 2015–2024", "XGBoost\nclassifier",
      [("Large fires missed", True), ("Fire occurrences missed", False), ("Burned area under-estimated", False)],
      ("Act: flag the fire", f"N. California, α = 0.25: {f_geo:.0%} of large\nfires missed (Standard CRC: {f_nat:.0%})"),
      ("Defer", "too few past years: hand over to\nfire managers (none in 2015–2024)"))

# ---------------- earthquake: the 2016 Pawnee event, Oklahoma, around Pawnee, Stillwater and Tulsa ----------------
sys.path.insert(0, str(E1)); sys.path.insert(0, str(E1 / "figure_redesign"))
import eq_common as EC
eu = pd.read_csv(E1 / "units.csv"); eu = eu[np.isclose(eu.alpha.fillna(-1), EC.ALPHA)]
emean = lambda s: eu[(eu.scheme == s) & (eu.region == "CEUS")].loss.mean()
e_geo, e_nat = emean("RegimeCRC (NSHM)"), emean("Global CRC")
ndef = int(eu[(eu.scheme == "RegimeCRC (NSHM)") & (eu.region == "CEUS")].lam.isna().sum())
b = pd.read_parquet(ROOT / "data" / "processed" / "eq_dyfi_boxes_conus_m4.5.parquet",
                    columns=["event", "x", "y", "cdi", "ev_lon", "ev_lat", "mag"])
pw = b[b.event == "us10006jxs"]
ex_, ey_ = gpd.GeoSeries(gpd.points_from_xy([pw.ev_lon.iloc[0]], [pw.ev_lat.iloc[0]]), crs=4326).to_crs(5070).iloc[0].coords[0]
EB = (ex_ - 25e3, ey_ - 75e3, ex_ + 100e3, ey_ + 50e3)                     # Pawnee to Tulsa, 125 km x 125 km (1:1)
pw = pw[pw.x.between(EB[0], EB[2]) & pw.y.between(EB[1], EB[3])]
CITIES = [("Pawnee", -96.80, 36.34, "left"), ("Stillwater", -97.06, 36.12, "below"), ("Tulsa", -95.99, 36.15, "leftof")]
cxy = gpd.GeoSeries(gpd.points_from_xy([c[1] for c in CITIES], [c[2] for c in CITIES]), crs=4326).to_crs(5070)


EBLOB = sbox(*EB).buffer(-18e3).buffer(16e3, quad_segs=24)                 # soft rounded frame, as the wildfire map


def eq_thumb(a):
    gpd.GeoSeries([EBLOB]).plot(ax=a, color=BASIN, edgecolor=BASIN_EDGE, linewidth=0.6, zorder=0)
    o = np.argsort(pw.cdi.to_numpy())
    sc = a.scatter(pw.x.to_numpy()[o], pw.y.to_numpy()[o], c=pw.cdi.to_numpy()[o], cmap=mpl.colors.LinearSegmentedColormap.from_list(
        "g", ["#D0D0D0", INK]), vmin=2, vmax=6, s=1.4, marker="s", lw=0, zorder=2)
    sc.set_clip_path(mpl.patches.PathPatch(MPath(np.asarray(EBLOB.exterior.coords)), transform=a.transData))
    a.plot(ex_, ey_, marker="o", ms=4.6, mfc=INK, mec="white", mew=0.6, zorder=6)                  # the epicentre: filled
    a.text(ex_ - 3000, ey_ + 3000, "M5.8", fontsize=7, color=INK, fontweight="bold", ha="right", va="bottom", path_effects=HALO,
           zorder=7)
    for (name, *_xy, side), pt in zip(CITIES, cxy):
        a.plot(pt.x, pt.y, marker="s", ms=3.2, mfc=TOWN, mec="white", mew=0.4, zorder=6)
        a.text(pt.x + (-3000 if side == "leftof" else 3000), pt.y + (-3500 if side == "below" else 3500), name, fontsize=6.5,
               color=TOWN, fontstyle="italic", ha="right" if side == "leftof" else "left", va="top" if side == "below" else "bottom",
               path_effects=HALO, zorder=7)
    scale_bar(a, EB[0] + 3000, EB[1] + 3000, 40, 1800)
    a.set_xlim(EB[0], EB[2]); a.set_ylim(EB[1], EB[3])


panel("c10_case_earthquake", "Earthquake", eq_thumb, f"Pawnee M5.8, 2016\n{len(pw):,} felt reports", "California\nIPE",
      [("Places shaken above issued", True), ("Damage (MMI ≥ VI) missed", False), ("Shaking extent under-estimated", False)],
      ("Act: issue intensity map", f"CEUS, α = 0.1: {e_geo:.0%} of places above\nissued (Standard CRC: {e_nat:.0%})"),
      ("Defer", f"too few past events: wait for felt\nreports ({ndef} early CEUS events)"))
