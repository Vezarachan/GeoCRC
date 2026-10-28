"""Shared inputs for the wildfire figures (EXP-004, R2 model without reporting fields, alpha 0.25, scored 2015-2024).
Style: the shared house style (regimecrc.figstyle.style(); Aptos, HEAD_PT 9 / BODY_PT 7 / SMALL_PT 6.5 at 180 mm)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP.parents[1] / "src"))
from regimecrc.figstyle import *          # noqa: F401,F403  style(), HEAD_PT, BODY_PT, SMALL_PT, colours, helpers
from regimecrc import above_alpha_test

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
ALPHA, YEAR0, YEAR1 = 0.25, 2015, 2024
NAMES = {"EACC": "Eastern Area", "GBCC": "Great Basin", "NRCC": "Northern Rockies", "NWCC": "Northwest",
         "ONCC": "Northern California", "OSCC": "Southern California", "RMCC": "Rocky Mountain", "SACC": "Southern Area",
         "SWCC": "Southwest"}
RULES = ["No calibration (default 0.5 cut-off)", "Standard CRC (one cut-off for all areas)", "GeoCRC (one cut-off per area)"]
KEY = {RULES[0]: "none", RULES[1]: "national", RULES[2]: "geo"}


def gaccs():
    g = gpd.read_file(EXP / "sample" / "gacc" / "nifc_gacc_boundaries_simplified.geojson")
    g = g[g.GACCAbbreviation != "AICC"].copy()
    g["geometry"] = g.geometry.make_valid().intersection(box(-125.5, 24, -66, 50))
    g = g.to_crs(5070).rename(columns={"GACCAbbreviation": "gacc"})
    g["geometry"] = g.geometry.simplify(2500)
    return g[["gacc", "geometry"]]


def units():
    u = pd.read_csv(EXP / "units.csv")
    return u[np.isclose(u.alpha, ALPHA) & (u.FIRE_YEAR >= YEAR0) & (u.audit == u.gacc)]


def per_gacc():
    """Per GACC and rule: mean share of large fires not flagged over GACC-years, and the true share of small fires flagged
    (small fires flagged / small fires, 2015-2024); plus the same over all GACCs (CONUS)."""
    u = units()
    out = []
    for rule, sch in ((RULES[1], "Global CRC"), (RULES[2], "RegimeCRC (GACC)")):
        x = u[u.scheme == sch]
        g = x.groupby("gacc").agg(miss=("loss", "mean"), sf=("small_flagged", "sum"), n=("n_fires", "sum"), nl=("n_large", "sum"))
        g["cost"] = g.sf / (g.n - g.nl)
        allr = dict(miss=x.loss.mean(), cost=x.small_flagged.sum() / (x.n_fires.sum() - x.n_large.sum()))
        out.append(pd.concat([g[["miss", "cost"]], pd.DataFrame([allr], index=["ALL"])]).assign(rule=rule))
    c8 = pd.read_csv(EXP / "c8_default_cutoff.csv").set_index("audit")
    out.append(c8.rename(columns={"mean_loss": "miss", "small_flagged_share": "cost"})[["miss", "cost"]].assign(rule=RULES[0]))
    v = pd.concat(out).rename_axis("gacc").reset_index()
    return v


def above_alpha_gaccs(level=0.05):
    """R6 F1: per rule, the GACCs whose mean share of large fires not flagged (over the GACC-years 2015-2024) is
    significantly above alpha: one-sided t test, Holm adjustment across the nine GACCs (regimecrc.above_alpha_test).
    No calibration = XGBoost at the default 0.5 cut-off (realism_units.csv; the same GACC means as c8_default_cutoff.csv,
    which per_gacc() plots)."""
    u = units()
    r = pd.read_csv(EXP / "realism_units.csv")
    r = r[(r.scheme == "XGBoost, uncalibrated default (0.5)") & (r.FIRE_YEAR >= YEAR0) & (r.audit == r.gacc)]
    out = {}
    for rule, d in ((RULES[0], r), (RULES[1], u[u.scheme == "Global CRC"]), (RULES[2], u[u.scheme == "RegimeCRC (GACC)"])):
        t = above_alpha_test(d, "gacc", ALPHA)
        out[rule] = set(t.loc[t.p_t_holm < level, "gacc"])
    return out


def sweep():
    s = pd.read_csv(EXP / "alpha_sweep.csv")
    s = s[s.audit != "ALL"]
    rows = []
    for (sch, a), g in s.groupby(["scheme", "alpha"]):
        rows.append(dict(scheme=sch, alpha=a, pooled=g.mean_loss.mean(), cost=g.small_flagged.sum() / g.small_fires.sum(),
                         n_holm=int((g.p_t_holm < 0.05).sum()), n_point=int((g.mean_loss > a).sum())))
    return pd.DataFrame(rows), s
