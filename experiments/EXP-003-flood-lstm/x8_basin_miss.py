"""R6 X8 (R6 G2): heterogeneity within regions. How are the misses of GeoCRC spread over the basins of a region?

Each region-year's GeoCRC setting (units.csv, alpha 0.3, after R6 X1) is applied to every flood of water years 2007-2018
in fig_extract_floods.csv (r = highest forecast over the 1-3 evenings before the flood / the model's 2-year flow; the
flood is warned when r >= lambda, as in run.basin_counts). A basin's miss share = its floods not warned / its floods.
Descriptive only: most basins have few floods, and the promise is regional, not per basin.

Per region: basins, median floods per basin, share of basins above alpha (all basins, and basins with >= 10 floods).
Map: gauge outlets coloured by miss share (grey at alpha), level-3 regions outlined.

    python x8_basin_miss.py
Outputs: x8_basin_miss.csv (per basin), x8_basin_miss_regions.csv (per region), figures/supp_basin_miss.{pdf,png}.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src"))
import run as R

ALPHA, MIN_FLOODS = 0.3, 10
NAMES = {"7030014940": "BC Pacific coast", "7030014250": "Oregon coast", "8030009560": "Mackenzie", "7030008720": "California",
         "7030014930": "Columbia", "7030073620": "Great Basin", "7030008710": "Colorado River", "7030049270": "Rio Grande",
         "7030022240": "Nelson-Saskatchewan", "7030047840": "Texas Gulf", "7030047060": "Mississippi-Missouri",
         "7030046750": "Lower Mississippi", "7030042040": "US Southeast", "7030034520": "Great Lakes-St Lawrence",
         "7030038340": "US Northeast", "7030034530": "Maritimes", "7030029460": "Newfoundland-Labrador"}   # as figures.py


def main():
    F = pd.read_csv(HERE / "fig_extract_floods.csv", dtype={"region": str})
    U = pd.read_csv(HERE / "units.csv", dtype={"region": str})
    m = U[(U.scheme == "RegimeCRC (HydroBASINS)") & (U.alpha == ALPHA)].set_index(["region", "wy"]).m
    F = F[(F.wy >= R.SCORE_FROM) & (F.wy <= 2018)].copy()
    F["m"] = [m.get((g, w), np.nan) for g, w in zip(F.region, F.wy)]
    assert F.m.notna().all(), "every scored region-year with floods has a GeoCRC setting (no deferral at alpha 0.3)"
    F["missed"] = F.r < F.m
    # check: the region-year miss shares equal the losses in units.csv
    chk = F.groupby(["region", "wy"]).missed.mean()
    ref = U[(U.scheme == "RegimeCRC (HydroBASINS)") & (U.alpha == ALPHA)].set_index(["region", "wy"]).loss.reindex(chk.index)
    assert np.allclose(chk, ref), float((chk - ref).abs().max())
    B = pd.read_csv(R.DATA / "basins.csv", dtype={"region": str})[["gauge_id", "gauge_lat", "gauge_lon", "region"]]
    P = F.groupby(["gauge_id", "region"]).agg(floods=("missed", "size"), miss=("missed", "mean")).reset_index()
    P = P.merge(B.drop(columns="region"), on="gauge_id")
    P.to_csv(HERE / "x8_basin_miss.csv", index=False)
    G = P.groupby("region").apply(lambda d: pd.Series(dict(
        name=NAMES[d.name], basins=len(d), floods_median=d.floods.median(), share_above=(d.miss > ALPHA).mean(),
        basins_10=int((d.floods >= MIN_FLOODS).sum()),
        share_above_10=(d.miss[d.floods >= MIN_FLOODS] > ALPHA).mean() if (d.floods >= MIN_FLOODS).any() else np.nan,
        region_loss=ref.loc[d.name].mean())), include_groups=False).reset_index()
    G.to_csv(HERE / "x8_basin_miss_regions.csv", index=False)
    pd.set_option("display.width", 200)
    print(G.round(3).to_string(index=False))
    print(f"all basins: {len(P)}, median floods {P.floods.median():.0f}; above alpha {np.mean(P.miss > ALPHA):.3f}; "
          f">= {MIN_FLOODS} floods: {int((P.floods >= MIN_FLOODS).sum())} basins, above alpha "
          f"{np.mean(P.miss[P.floods >= MIN_FLOODS] > ALPHA):.3f}")
    draw(P)


def draw(P):
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from regimecrc.figstyle import style, DIV
    style()
    h = pd.concat([gpd.read_file(R.DATA / "hydrobasins" / f"hybas_{r}_lev03_v1c.shp") for r in ("na", "ar")])
    h = h[h.HYBAS_ID.astype(str).isin(P.region.unique())].to_crs("ESRI:102008")
    h["geometry"] = h.geometry.simplify(4000)
    pts = gpd.GeoDataFrame(P, geometry=gpd.points_from_xy(P.gauge_lon, P.gauge_lat), crs=4326).to_crs("ESRI:102008")
    pts = pts.sort_values("floods")
    fig, ax = plt.subplots(figsize=(5.2, 4.9))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.13)
    h.plot(ax=ax, facecolor="#F7F7F7", edgecolor="#555", lw=0.5)
    norm = TwoSlopeNorm(vmin=0, vcenter=ALPHA, vmax=1)
    ax.scatter(pts.geometry.x, pts.geometry.y, c=pts.miss, cmap=DIV, norm=norm, s=4 + 1.2 * pts.floods.clip(upper=40),
               edgecolor="#333", linewidth=0.2, zorder=3)
    ax.set_axis_off(); ax.set_aspect("equal")
    cax = fig.add_axes([0.25, 0.085, 0.50, 0.02])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=DIV), cax=cax, orientation="horizontal")
    cb.set_ticks([0, ALPHA, 0.5, 1]); cb.set_ticklabels(["0", "α = 0.3", "0.5", "1"]); cb.ax.tick_params(labelsize=6)
    cb.set_label("share of the basin's floods not warned, 2007-2018", fontsize=6.5)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"supp_basin_miss.{ext}", dpi=300)


if __name__ == "__main__":
    main()
