"""Shared settings for the flood figures (EXP-003 outputs; HydroBASINS L3 polygons).

Defaults: EXP = the nearest parent folder holding run.py and units.csv (EXP-003-flood-lstm); OUT = ./out; SHP = $REGIMECRC_DATA/caravan/hydrobasins
(the folder run.py's fetch step writes hybas_{na,ar}_lev03_v1c.shp to); CUR = <project>/figures/flood_F1_procedure.png."""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import matplotlib as mpl

HERE = Path(__file__).resolve().parent
_SRC = next((q / "src" for q in HERE.parents if (q / "src" / "regimecrc").exists()), None)
if _SRC is not None and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from regimecrc.figstyle import style as _house_style, head_font, head_dx, HEAD_PT, BODY_PT, SMALL_PT


def paths():
    root = os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    exp = next((q for q in HERE.parents if (q / "units.csv").exists() and (q / "run.py").exists()), HERE.parent)
    ap.add_argument("--exp", default=str(exp))
    ap.add_argument("--shp", default=str(Path(root) / "caravan" / "hydrobasins"))
    ap.add_argument("--cur", default=str(Path(exp).parents[1] / "figures" / "flood_F1_procedure.png"))
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    return a.out, a.exp, a.shp, a.cur

NAMES = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie",
         "7030008720": "California", "7030014930": "Columbia", "7030073620": "Great Basin",
         "7030008710": "Colorado River", "7030049270": "Rio Grande", "7030022240": "Nelson-Saskatchewan",
         "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri", "7030046750": "Lower Mississippi",
         "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence", "7030038340": "US Northeast",
         "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}
ALPHA, YEAR = 0.3, 2013
RULES = ["No calibration (λ = 1)", "Standard CRC (one λ for all regions)", "GeoCRC (one λ per region)"]
SCHEME = {"alert at q2 (uncalibrated)": RULES[0], "Global CRC": RULES[1], "RegimeCRC (HydroBASINS)": RULES[2]}
GEO_BLUE, NAT_GREY, NONE_GREY, ALPHA_RED = "#1F4E99", "#7F7F7F", "#A6A6A6", "#B03A3A"
DIV = mpl.colors.LinearSegmentedColormap.from_list("d", ["#2B6CB0", "#EDEDED", "#B2182B"])
SEQ = mpl.colors.LinearSegmentedColormap.from_list("s", ["#F3EEF7", "#5B2A86"])
NMISS = mpl.colors.TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=0.7)
NDAYS = mpl.colors.LogNorm(1, 60)


def style():
    """House style shared by every case (regimecrc.figstyle.style): Aptos, body 7 pt, ticks and legends 6.5 pt."""
    _house_style()


def load(exp, shp):
    u = pd.read_csv(f"{exp}/units.csv"); u["region"] = u.region.astype(str)
    sw = pd.read_csv(f"{exp}/alpha_sweep.csv"); sw["audit"] = sw.audit.astype(str)
    h = pd.concat([gpd.read_file(f"{shp}/hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    h["region"] = h.HYBAS_ID.astype(str); h = h.to_crs("ESRI:102008")
    h["geometry"] = h.geometry.simplify(2500)               # 2.5 km: invisible at print size, keeps files small
    return u, sw, h


def per_region(u):
    x = u[u.scheme.isin(SCHEME) & ((u.alpha == ALPHA) | u.alpha.isna()) & (u.wy >= 2007)].copy()
    x["rule"] = x.scheme.map(SCHEME)
    v = x.groupby(["rule", "region"]).agg(miss=("loss", "mean"), days=("days", "mean")).reset_index()
    pooled = x.groupby("rule").agg(miss=("loss", "mean"), days=("days", "mean"))
    return v, pooled


_CLIP = {}


def basemap(ax, h, study, pad=0.03):
    from shapely.geometry import box
    xmin, ymin, xmax, ymax = study.total_bounds; p = pad * (xmax - xmin)
    key = (len(h), round(xmin), round(ymin))
    if key not in _CLIP:                                     # clip so no clipped-away paths remain in the PDF
        _CLIP[key] = h.clip(box(xmin - p, ymin - p, xmax + p, ymax + p))
    _CLIP[key].plot(ax=ax, color="#F4F4F2", edgecolor="#DDDDDD", linewidth=0.3)   # 0.3 pt: line floor
    ax.set_xlim(xmin - p, xmax + p); ax.set_ylim(ymin - p, ymax + p); ax.set_axis_off()


def panel_label(ax, letter, title, x=0.0, y=1.0, size=HEAD_PT):
    """House panel heading: bold letter, regular sentence-case title, same size."""
    from matplotlib.transforms import offset_copy
    ax.text(x, y, letter, transform=ax.transAxes, fontproperties=head_font(True, size), va="bottom", ha="left")
    ax.text(x, y, title, transform=offset_copy(ax.transAxes, fig=ax.figure, x=head_dx(size), units="points"),
            fontproperties=head_font(False, size), va="bottom")


def fit_labels(ax, fig, gdf, col, fmt, norm, kind, fs=SMALL_PT):
    """Write a value inside a region only where the whole label box fits inside the polygon (no boundary crossing)."""
    from shapely.geometry import box
    fig.canvas.draw()
    x0, x1 = ax.get_xlim(); w_pt = ax.get_window_extent().width * 72 / fig.dpi
    upp = (x1 - x0) / w_pt                                     # map units per point
    for _, r in gdf.iterrows():
        val = r[col]; txt = fmt.format(val)
        p = r.geometry.representative_point()
        bw, bh = (0.62 * fs * len(txt) + 3) * upp, (fs + 3) * upp
        if not box(p.x - bw / 2, p.y - bh / 2, p.x + bw / 2, p.y + bh / 2).within(r.geometry):
            continue
        nv = norm(val)
        dark = (nv > 0.8 or nv < 0.2) if kind == "div" else nv > 0.6
        ax.text(p.x, p.y, txt, ha="center", va="center", fontsize=fs, color="white" if dark else "#222")
