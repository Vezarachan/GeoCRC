"""Example data of the README quickstart: every flood of water years 1998-2018 in the 1,207 study basins, with its
region, water year and r (the highest forecast over the 1-3 evenings before the flood's first day, divided by the model's
own 2-year flow; the flood is warned at multiplier m exactly when r >= m). Read from fig_extract_floods.csv.

    python example_data.py
Output: examples/flood_floods.csv (repository root).
"""
from pathlib import Path
import sys
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "EXP-005-risk-budget"))
from supp_tables import FLOOD                                               # HydroBASINS id -> region name

F = pd.read_csv(HERE / "fig_extract_floods.csv", dtype={"region": str})
F = F[F.region.isin(FLOOD)]
out = pd.DataFrame({"region": F.region.map(FLOOD), "water_year": F.wy, "r": F.r.clip(lower=0).round(6)})
(ROOT / "examples").mkdir(exist_ok=True)
out.to_csv(ROOT / "examples" / "flood_floods.csv", index=False)
print(f"wrote examples/flood_floods.csv: {len(out):,} floods, {out.region.nunique()} regions, water years {out.water_year.min()}-{out.water_year.max()}")
