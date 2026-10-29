"""GeoCRC on the paper's flood alerts: 17 HydroBASINS regions of North America, tolerance alpha = 0.3.

The decision. A forecast model gives every basin, each evening, the highest flow expected in the next three days. The rule
alerts a basin when this forecast reaches m times the basin's flood level. A lower m means more alerts: fewer floods are
missed, and more days are spent on alert. GeoCRC chooses m for each region and year.

The data. flood_floods.csv has one row per flood of water years 1998-2018: its region, its water year and r, the forecast
on the evenings before the flood divided by the flood level. The flood is warned at multiplier m exactly when r >= m.

    python examples/flood_quickstart.py        (after pip install -e .)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from geocrc import crc_threshold, time_forward, has_loss, above_alpha_test

floods = pd.read_csv(Path(__file__).with_name("flood_floods.csv"))
# Candidate multipliers m, from the least to the most cautious: 100 values from 5 down to 0.1, evenly spaced on a
# log scale (each about 4% below the previous), then 0, which alerts every day and so misses no flood.
# GeoCRC picks the first, least cautious one whose calibration risk stays within alpha.
mults = np.r_[np.geomspace(5, 0.1, 100), 0.0]
grid = np.arange(len(mults))                       # GeoCRC works on positions in this list: a larger position is more cautious
ALPHA = 0.3                                        # the tolerance: on average, at most 30% of a region's floods missed


def loss_curve(r):
    """The loss of a unit (a region-year) at every multiplier: the share of its floods that the multiplier misses."""
    r = np.asarray(r)
    return np.array([np.mean(r < m) for m in mults])


# 1. One decision: the multiplier of each region for water year 2013, set from its own earlier years only.
past = floods[floods.water_year < 2013]
setting = {}
for region, d in past.groupby("region"):
    curves = np.array([loss_curve(y.r) for _, y in d.groupby("water_year")])   # one curve per earlier year with floods
    k = crc_threshold(curves, grid, ALPHA)                                      # NaN: too little history, defer to experts
    setting[region] = mults[int(k)]
pooled = np.array([loss_curve(y.r) for _, y in past.groupby("water_year")])     # standard CRC: all regions pooled
m_std = mults[int(crc_threshold(pooled, grid, ALPHA))]
print(f"Water year 2013. Standard CRC: one multiplier {m_std:.2f} for every region. GeoCRC:")
print(pd.Series(setting).sort_values().round(2).to_string())
# The decision on every evening of 2013: alert basin b of region g when forecast_b >= setting[g] * flood_level_b.

# 2. The same decision, made every year of 2007-2018 from the years before it (a replay of the past).
ry = [(g, y, loss_curve(d.r)) for (g, y), d in floods.groupby(["region", "water_year"])]
region = np.array([g for g, _, _ in ry]); year = np.array([y for _, y, _ in ry]); curves = np.array([c for *_, c in ry])
score = year >= 2007
k_geo, loss_geo = time_forward(year, region, curves, grid, ALPHA, calib=has_loss(curves), score=score)

ny = np.array(sorted(floods.water_year.unique()))                               # standard CRC: one unit per year
k_nat, _ = time_forward(ny, np.zeros(len(ny)), np.array([loss_curve(floods.r[floods.water_year == y]) for y in ny]), grid, ALPHA)
k_std = dict(zip(ny, k_nat))
loss_std = np.array([c[int(k_std[y])] if s else np.nan for y, c, s in zip(year, curves, score)])

res = pd.DataFrame({"region": region, "year": year, "standard": loss_std, "geocrc": loss_geo})[score]
table = res.groupby("region")[["standard", "geocrc"]].mean()
table["standard fails"] = above_alpha_test(res, "region", ALPHA, loss="standard").set_index("region").p_t_holm < 0.05
print("\nShare of floods missed, 2007-2018:")
print(table.sort_values("standard", ascending=False).round(3).to_string())
print(f"Pooled: standard CRC {res.standard.mean():.3f}, GeoCRC {res.geocrc.mean():.3f}")

# 3. Your own loss and risk. Here the risk is the expected number of floods a region misses in a year, at most one; the loss
# of a region-year is the number of its floods missed, capped at B = 5 so that it is bounded. Any loss works if it is
# bounded by B, does not grow as the setting becomes more cautious, and is at most alpha at the most cautious setting.
def missed_floods(r, cap=5):
    r = np.asarray(r)
    return np.array([min((r < m).sum(), cap) for m in mults])

curves = np.array([missed_floods(y.r) for _, y in past[past.region == "Rio Grande"].groupby("water_year")])
k = crc_threshold(curves, grid, alpha=1.0, B=5)       # at most one missed flood per year, on average
print(f"\nRio Grande, 2013, at most one missed flood a year: multiplier {mults[int(k)]:.2f}")
