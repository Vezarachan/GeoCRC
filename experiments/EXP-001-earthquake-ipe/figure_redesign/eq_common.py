"""Shared inputs for the earthquake figures (EXP-001, California IPE used nationwide, alpha 0.1, scored 2007-2024)."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP)); sys.path.insert(0, str(EXP.parents[1] / "src"))
from regimecrc.figstyle import *          # noqa: F401,F403
import run as R

OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
ALPHA = 0.1
NEED = int(np.ceil(1 / ALPHA - 1 - 1e-12))
RULES = ["No calibration (California model as is)", "Standard CRC (one margin for both regions)", "GeoCRC (one margin per region)"]
KEY = {RULES[0]: "none", RULES[1]: "national", RULES[2]: "geo"}
SHORT = {"No calibration": RULES[0], "One national CRC": RULES[1], "GeoCRC": RULES[2]}   # keys: labels stored in eq_event_decisions.csv
REGC = {"West": REGION_COLS[2], "CEUS": REGION_COLS[0]}             # identity colours shared with the other cases


def regions():
    """West and CEUS ground-motion domains clipped to the conterminous US (outline = union of the NIFC GACC polygons)."""
    g = gpd.read_file(EXP.parent / "EXP-004-fpa-fod" / "sample" / "gacc" / "nifc_gacc_boundaries_simplified.geojson")
    g = g[g.GACCAbbreviation != "AICC"]
    us = g.geometry.make_valid().intersection(box(-125.5, 24, -66, 50)).union_all()
    w = R.wus_polygon("2018")
    d = gpd.GeoDataFrame({"region": ["West", "CEUS"]}, geometry=[us.intersection(w), us.difference(w)], crs=4326).to_crs(5070)
    d["geometry"] = d.geometry.simplify(2500)
    return d


def decisions():
    t = pd.read_csv(EXP / "eq_event_decisions.csv")
    t["rule"] = t.rule.map(SHORT)
    return t
