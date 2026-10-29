# GeoCRC — geospatial conformal risk control for decisions taken from GeoAI models

Code for *"GeoCRC: Regionally Risk-controlled Spatial Decision Making for Disaster Management"*
(International Journal of Geographical Information Science, under review).

> Naming note: the method is implemented in the `geocrc` package (`src/geocrc/`). In the output
> tables of the analysis, `RegimeCRC (...)` is GeoCRC (its working name during the analysis) and
> `Global CRC` is the paper's standard CRC.

GeoCRC is a post-hoc, model-agnostic layer between a GeoAI model and a decision. The decision maker
states what counts as a failure (the loss) and how often it may occur on average (the tolerance
α). GeoCRC then chooses, within each expert-defined region and from that region's earlier events
only, the least cautious setting of the decision rule whose expected loss stays within α
(conformal risk control applied within regions). It reports the cost of each regional promise and
defers the decision to experts where a region has too few earlier events
(fewer than ⌈1/α − 1⌉). The paper applies it to flood alerts (LSTM forecast, 17 HydroBASINS
regions), wildfire flags (XGBoost classifier, 9 GACCs) and post-earthquake intensity (an intensity
prediction equation used outside California, 2 NSHM regions) in North America.

## Install

Download or clone this repository, then, in its folder:

```bash
pip install -e .                      # the geocrc package, with numpy, pandas, scipy and scikit-learn
pip install -r requirements.txt       # only to reproduce the paper's three cases
```

## Quickstart

**What GeoCRC needs.** Decisions are taken for *units*: an event (an earthquake) or a region-period (a
region-year of floods). Each unit has a region, a time and a *loss curve*: its loss at every setting λ of
the decision rule, for example the share of its events that the rule misses. λ runs over a grid of
candidate settings, ordered from the least to the most cautious. If your rule becomes more cautious as
its parameter goes down, such as an alert threshold, use the position in the ordered list as λ.
`step_curve(r, grid)` builds a loss curve from r, the setting each event would have needed: an event is
missed when r > λ.

**What it returns.** For each unit to decide, the least cautious λ whose calibration risk on the earlier
units of the same region stays within the tolerance α. With fewer than ⌈1/α − 1⌉ earlier units, the
region has too little history and the unit is deferred (λ is NaN).

### 1. One region, one decision

```python
import numpy as np
from geocrc import step_curve, crc_threshold

grid = np.linspace(0, 3, 301)                    # candidate safety margins λ; a larger λ is more cautious
rng = np.random.default_rng(0)
past = [rng.normal(0.5, 0.6, 50) for _ in range(12)]     # 12 past events: the margin 50 places would have needed
curves = np.array([step_curve(r, grid) for r in past])   # one loss curve per event: share of places missed at λ
lam = crc_threshold(curves, grid, alpha=0.1)             # expected share missed on the next event <= 0.1
print(f"margin for the next event: {lam:.2f}")           # 1.60
```

### 2. Several regions, decided over time

```python
import numpy as np, pandas as pd
from geocrc import step_curve, time_forward, has_loss, above_alpha_test

grid = np.linspace(0, 3, 301)
rng = np.random.default_rng(1)
year = np.repeat(np.arange(2000, 2024), 2)                # one unit per region and year
region = np.tile(["West", "East"], 24)
needed = [rng.normal(0.2 if g == "West" else 1.2, 0.5, 40) for g in region]   # the model is worse in the East
curves = np.array([step_curve(r, grid) for r in needed])

score = year >= 2010                                      # decide 2010-2023, each year from earlier years only
kw = dict(calib=has_loss(curves), score=score, infeasible="conservative")
lam_geo, loss_geo = time_forward(year, region, curves, grid, alpha=0.1, **kw)                    # GeoCRC
lam_std, loss_std = time_forward(year, np.full(len(year), "all"), curves, grid, alpha=0.1, **kw) # standard CRC

res = pd.DataFrame({"year": year, "region": region, "lam_std": lam_std, "loss_std": loss_std,
                    "lam_geo": lam_geo, "loss_geo": loss_geo})[score]
print(res.groupby("region")[["lam_std", "lam_geo", "loss_std", "loss_geo"]].mean().round(2))
#         lam_std  lam_geo  loss_std  loss_geo
# East       1.73     2.09      0.17      0.05
# West       1.73     1.04      0.00      0.06
print(above_alpha_test(res, "region", alpha=0.1, loss="loss_std")[["region", "p_t_holm"]].round(4))
# East 0.0003, West 1.0: under standard CRC the East is significantly above α
```

Standard CRC gives both regions one margin: the East misses 17% of its places, significantly more than
α = 0.1 (Holm-adjusted p < 0.001), and the West is over-protected. GeoCRC raises the East's margin and
lowers the West's, and both stay near α.

### 3. Your own data

```python
# events: one row per event (or place), with its unit, region, time and the setting r it would have needed
g = events.groupby("unit")
curves = np.array([step_curve(d.r, grid) for _, d in g])
meta = g.agg(region=("region", "first"), time=("time", "first"))
score = (meta.time >= 2010).to_numpy()                    # the units to decide; all units can calibrate later ones
lam, loss = time_forward(meta.time.to_numpy(), meta.region.to_numpy(), curves, grid, alpha=0.1,
                         calib=has_loss(curves), score=score, infeasible="conservative")
out = meta.assign(lam=lam, loss=loss)[score]              # one row per decided unit: its setting and realised loss
```

In `out`, NaN in `lam` means the unit was deferred; the end of the grid means the region's history allows
no other setting (non-informative). A unit without
an event, such as a region-year without floods, has a NaN loss curve. `has_loss` leaves it out of
calibration, and it still receives a setting and a cost.

Main functions:

| Function | What it does |
|---|---|
| `crc_threshold`, `plugin_threshold` | the CRC setting from past loss curves (with the floor), and the plug-in baseline |
| `time_forward` | GeoCRC: one setting per region and time from strictly earlier units of the region |
| `time_forward_nested` | the same with learned sub-regions inside a parent partition (GeoRegime ablation) |
| `audit.summarise`, `summarise_weighted` | regional losses with unit or year-clustered bootstrap intervals |
| `above_alpha_test`, `paired_test`, `between_region_test` | regions above α (Holm), paired rule comparisons, between-region spread (permutation) |
| `effective_target`, `min_units`, `unit_status` | effective target α_n, minimum history, certified / non-informative / deferred |
| `regimes.nested_georegimes` | GeoRegime: data-driven regions where no expert partition exists |

## Layout

```
src/geocrc/                       the method: CRC within regions, time-forward calibration, regional tests, learned regions; unit tests
src/paperfigs/                    figure style and plotting helpers of the paper (not part of the method)
experiments/
  EXP-003-flood-lstm/             flood alerts: data, LSTM training, GeoCRC runs, sensitivity, figures
    figure_redesign_2026-10-13/final/   flood figures (method, results, supplement)
  EXP-004-fpa-fod/                wildfire flags: data, feature table, XGBoost, GeoCRC runs, figures
    figure_redesign/              wildfire figures
  EXP-001-earthquake-ipe/         earthquake intensity: DYFI data, IPE, GeoCRC runs, figures
    figure_redesign/              earthquake figures
  EXP-005-risk-budget/            cross-case analyses, supplementary tables, Figures 1-3
```

Every script writes its outputs (CSV tables) next to itself; figures of the case folders go to their
`out/` folder, the cross-case figures to `figures/` and the LaTeX tables to `manuscript/tables/`.

## Environment

Python 3.11. Tested with the versions in `requirements.txt`:

```
pip install -r requirements.txt
```

Point the code to a local data folder (raw data and large intermediate files live there) and make
the package importable:

```bash
export REGIMECRC_DATA=/path/to/data          # see "Data" below for its layout
export PYTHONPATH=$PWD/src
mkdir -p figures manuscript/tables data/processed
```

## Data

All data are public. The fetch scripts download them into `$REGIMECRC_DATA`; the links below are the
sources and versions used.

| Case | Data | Version | Link | Place under `$REGIMECRC_DATA/` |
|---|---|---|---|---|
| Flood | Caravan (CAMELS and HYSETS subsets: ERA5-Land forcing, streamflow, attributes), CC BY 4.0 | v1.6 | https://doi.org/10.5281/zenodo.15529786 (`Caravan-nc.tar.gz`, 24.8 GB) | `caravan/` (`fetch.py --only caravan`) |
| Flood | HydroBASINS, North America (`na`) and Arctic (`ar`), levels 2, 3 and 4 | v1c | https://www.hydrosheds.org/products/hydrobasins (e.g. https://data.hydrosheds.org/file/hydrobasins/standard/hybas_na_lev03_v1c.zip) | `caravan/hydrobasins/` (`fetch.py --only hybas` gets level 3) |
| Wildfire | Fire Program Analysis fire-occurrence database (FPA FOD), 1992-2024 | 7th edition (RDS-2013-0009.7) | https://doi.org/10.2737/RDS-2013-0009.7 | `fpa_fod/fpa_fod_7th/` |
| Wildfire | gridMET daily fire weather (erc, bi, fm1000, vpd, vs, th) | 1991-2024 | https://www.climatologylab.org/gridmet.html (files: https://www.northwestknowledge.net/metdata/data/) | `fpa_fod/gridmet/` |
| Wildfire | NIFC Geographic Area Coordination Center boundaries | current public layer | https://data-nifc.opendata.arcgis.com/ (GACC Boundaries) | `fpa_fod/gacc/nifc_gacc_boundaries.geojson` |
| Earthquake | USGS ComCat catalogue and "Did You Feel It?" 1 km boxes, M ≥ 4.5, 2000-2024 | queried 2026-10 | https://earthquake.usgs.gov/fdsnws/event/1/ | `eq_dyfi/` (`fetch.py list / fetch / build`) |
| Earthquake | USGS NSHM 1996-2018 WUS/CEUS boundary | nshmp-haz 2.11.4 | https://code.usgs.gov/ghsc/nshmp/nshmp-haz/-/raw/2.11.4/etc/nshm/wus-ceus-boundary.geojson | `eq_dyfi/aux/nshm2014-2018_wus-ceus-boundary.geojson` |
| Earthquake | USGS NSHM 2023 active-crust grid polygon (boundary sensitivity) | nshm-conus 6.0.0 | https://code.usgs.gov/ghsc/nshmp/nshms/nshm-conus/-/raw/6.0.0/active-crust/grid/features/grid-system-active.geojson | `eq_dyfi/aux/nshm2023_grid-system-active.geojson` |
| Earthquake | GHS-POP population grid, epoch 2020, 1 km Mollweide (people issued MMI ≥ VI) | R2023A | https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/GHS_POP_E2020_GLOBE_R2023A_54009_1000/V1-0/GHS_POP_E2020_GLOBE_R2023A_54009_1000_V1_0.zip | `eq_dyfi/aux/ghs_pop/` |

The fetch and build steps (run from each case folder):

```bash
# flood
python experiments/EXP-003-flood-lstm/fetch.py --only hybas,caravan
# wildfire
python experiments/EXP-004-fpa-fod/fetch.py --out $REGIMECRC_DATA/fpa_fod
python experiments/EXP-004-fpa-fod/build.py                       # -> fpa_fod/fod_features.parquet
# earthquake
cd experiments/EXP-001-earthquake-ipe
python fetch.py list --minmag 4.5 && python fetch.py fetch --minmag 4.5
python fetch.py add --event nc75095651 --minmag 4.5               # 2024 Cape Mendocino mainshock, outside the query box
python fetch.py build --minmag 4.5                                # -> data/processed/eq_dyfi_boxes_conus_m4.5.parquet
```

## What runs where

- **Stage 1 — models** (the only long step): the flood LSTM is trained once on water years
  1982-1997 and frozen (`EXP-003/train.py`, writes `lstm.pt` and the forecasts `pred.parquet`;
  `train.py --basins basins.csv --train-end 1993-09-30 --tag _s93` trains the structure-fold model
  used only by the GeoRegime ablation). The wildfire XGBoost model is refit inside
  `EXP-004/run.py` (fixed settings, `random_state=0`). The earthquake model is a fixed equation.
- **Stage 2 — calibration and audit** (CPU, minutes per run): the case runners score every
  region-year or event time-forward under no calibration, standard CRC, the regional plug-in and
  GeoCRC, and write the unit tables and summaries.
- **Stage 3 — figures and tables**: read only the CSV outputs of Stage 2.

Order per case:

```bash
# flood (EXP-003)
python train.py && python train.py --basins basins.csv --train-end 1993-09-30 --tag _s93
python run.py && python sweep.py && python realism.py
python fig_extracts.py && python fig_extract_floods.py && python figures.py table
# wildfire (EXP-004)
python run.py && python sweep.py && python realism.py && python x10_recalibration.py
python figure_redesign/fire_extract.py
# earthquake (EXP-001)
python run.py && python sweep.py && python realism.py && python x2_calib2007.py
python figure_redesign/eq_extract.py
```

## Reproducing the paper

After Stage 2 of all three cases (commands run from the folder of the script):

| Paper element (output file in `figures/` or `manuscript/tables/`) | Command |
|---|---|
| Fig. 1 (`fig_concept`) | drafted from components by `EXP-005/fig_component_*.py` and `fig_concept.py`; assembled in a vector editor (source `figures/src/fig_concept.afdesign`) |
| Fig. 2 (`fig_method`, simulated) | `python EXP-005/fig_method.py` (writes `out/method_draft`; finished in a vector editor, source `figures/src/fig_method.afdesign`) |
| Fig. 3 (`fig_design`) | `python EXP-005/fig_design.py` |
| Fig. 4, 7 (`fig_flood-method`, `fig_flood-results`); static tolerance figure `figS_flood-tolerance` | `python EXP-003/figure_redesign_2026-10-13/final/fig_flood_{method,results,supp}.py` (writes `out/`) |
| Fig. 5, 8 (`fig_wildfire-method`, `fig_wildfire-results`); static tolerance figure `figS_wildfire-tolerance` | `python EXP-004/figure_redesign/fig_fire_{method,results,supp}.py` (writes `out/`) |
| Fig. 6, 9 (`fig_earthquake-method`, `fig_earthquake-results`); static tolerance figure `figS_earthquake-tolerance` | `python EXP-001/figure_redesign/fig_eq_{method,results,supp}.py` (writes `out/`) |
| Supplementary Fig. S1 (`figS_regions`) | `python EXP-005/fig_regions.py` |
| Online supplement (`docs/index.html`, served by GitHub Pages; a copy in `manuscript/online/`): the method walk-through and Sections O1-O9 | `python EXP-005/build_online_supplement.py` (reads the outputs listed below and the data root; walk-through data from `online_method_steps.py`) |
| O2 regional results, O4 tolerance sweep | `python EXP-005/supp_tables.py` |
| O3 power of the regional test; regions above α by chance | `python EXP-005/power_analysis.py`; `python EXP-005/x9_chance_count.py` |
| O4 cost at equal worst-region risk | `python EXP-005/figures.py` (risk-budget table and frontier), then `python EXP-005/supp_tables_r6.py` |
| O5 agency-style rules and recalibration | `python EXP-005/supp_realism_tables.py` (from each case's `realism_table.csv`) |
| O6 robustness | flood: `fl7_static_indices.py --predict` then `run.py --tag _fl7`; `run.py --obs-only`; `run.py --decluster 7`; `run.py --rp 5`; `fl8_q2pred.py`. Wildfire: `fi7_sensitivity.py`, `c8_default_cutoff.py`. Earthquake: `x2_calib2007.py` |
| O7 learned regions | printed by the three `run.py` (GeoRegime rows of the unit tables) |
| O7 scale and zoning | `python EXP-003/x5_maup.py` |
| O7 misses within regions (static figure `figS_basin-misses`) | `python EXP-003/x8_basin_miss.py` |
| O8 short history (static figure `figS_short-history`) | `python EXP-003/x6_short_history.py && python EXP-005/fig_short_history.py` |
| O9 stability over time | `python EXP-005/x11_time_trend.py` |
| Discussion, Spearman ρ of λ against forecast skill | `python EXP-005/confidence_extract.py` |
| Unit tests | `python -m pytest src/geocrc/tests -q` |

`EXP-00N` stands for `experiments/EXP-00N-...`.

## Determinism

Calibration, audits and tables are deterministic given the model outputs; the bootstrap intervals
and permutation tests use fixed seeds. The LSTM is trained with fixed seeds (`torch.manual_seed(0)`),
but retraining on other hardware may change the forecasts slightly; the XGBoost model uses
`random_state=0`.

## Citing

```bibtex
@article{geocrc2026,
  title   = {GeoCRC: Regionally Risk-controlled Spatial Decision Making for Disaster Management},
  author  = {Anonymous Author(s)},
  journal = {International Journal of Geographical Information Science},
  year    = {2026},
  note    = {under review; code: https://anonymous.4open.science/r/GeoCRC-2866/}
}
```

## License

MIT (see `LICENSE`). The data are not covered by this licence; each source keeps its own terms (for example, Caravan is CC BY 4.0).
