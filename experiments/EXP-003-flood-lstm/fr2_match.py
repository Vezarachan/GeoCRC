"""EXP-003 R3 F-R2 go/no-go: match the GRDC gauges of Nearing et al. (2024) to the Caravan basins of this case.

Inputs (local data root, not redistributed):
  grdc_nearing2024/grdc_catalogue/GRDC_Stations.xlsx  GRDC station catalogue (portal.grdc.bafg.de/grdc/grdc_stations.zip,
                                                      downloaded 2026-10-14): grdc_no, lat, long, area (km2)
  grdc_nearing2024/gauge_groups/{united_states,canada}.txt  GRDC ids with Google-model output (paper repo, gauge_groups/
                                                      dual_lstm/country_splits)
  caravan/basins.csv                                  the 1,207 basins (gauge_lat, gauge_lon, area, region)
Rule: a basin matches the nearest model gauge within MAX_KM whose drainage area differs by at most MAX_AREA (relative,
symmetric: |log(a1 / a2)| <= log(1 + MAX_AREA)); one GRDC gauge per basin and one basin per GRDC gauge (closest pair kept).
Main rule 5 km / 20%; sensitivity 2 km / 10% and 10 km / 30%.
Go if at least 10 HydroBASINS regions keep at least 20 matched basins (R3 F-R2).

Outputs (this folder): fr2_match.csv (basin, grdc_no, distance, area ratio; main rule), fr2_match_regions.csv.
"""
from __future__ import annotations
import os, re, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("REGIMECRC_DATA", str(Path.home() / "Academy/Research/Project/2026/RegimeCRC/dataset")))
G = ROOT / "grdc_nearing2024"
RULES = {"main (5 km, 20%)": (5.0, 0.20), "strict (2 km, 10%)": (2.0, 0.10), "loose (10 km, 30%)": (10.0, 0.30)}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def read_sheet1(path):
    """First worksheet of an .xlsx with inline strings (no openpyxl needed)."""
    root = ET.fromstring(zipfile.ZipFile(path).read("xl/worksheets/sheet1.xml"))
    rows = []
    for r in root.iter(NS + "row"):
        row = {}
        for c in r.iter(NS + "c"):
            col = re.match(r"[A-Z]+", c.get("r")).group()
            t = c.find(f"{NS}is/{NS}t"); v = c.find(NS + "v")
            row[col] = t.text if t is not None else (v.text if v is not None else None)
        rows.append(row)
    head = rows[0]
    return pd.DataFrame([{head[k]: r.get(k) for k in head} for r in rows[1:]])


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def match(B, S, max_km, max_area):
    d = haversine(B.gauge_lat.to_numpy()[:, None], B.gauge_lon.to_numpy()[:, None], S.lat.to_numpy()[None], S.long.to_numpy()[None])
    lr = np.abs(np.log(B.area.to_numpy()[:, None] / S.area.to_numpy()[None]))
    ok = (d <= max_km) & (lr <= np.log1p(max_area))
    i, j = np.nonzero(ok)
    P = pd.DataFrame(dict(i=i, j=j, dist_km=d[i, j], log_area_ratio=lr[i, j])).sort_values(["dist_km", "log_area_ratio"])
    P = P.drop_duplicates("i").drop_duplicates("j")                       # one-to-one, closest pairs first
    return pd.DataFrame(dict(gauge_id=B.gauge_id.to_numpy()[P.i], region=B.region.to_numpy()[P.i], grdc_no=S.grdc_no.to_numpy()[P.j],
                             dist_km=P.dist_km.to_numpy(), area_ratio=np.exp(P.log_area_ratio.to_numpy())))


def main():
    S = read_sheet1(G / "grdc_catalogue" / "GRDC_Stations.xlsx")
    for c in ("lat", "long", "area"):
        S[c] = pd.to_numeric(S[c], errors="coerce")
    S["grdc_no"] = S.grdc_no.astype(str).str.replace(r"\.0$", "", regex=True)
    ids = {l.strip().replace("GRDC_", "") for f in ("united_states.txt", "canada.txt") for l in open(G / "gauge_groups" / f) if l.strip()}
    S = S[S.grdc_no.isin(ids) & S.lat.notna() & (S.area > 0)].reset_index(drop=True)
    B = pd.read_csv(ROOT / "caravan" / "basins.csv", dtype={"region": str}, usecols=["gauge_id", "gauge_lat", "gauge_lon", "area", "region"])
    print(f"{len(ids)} model gauges listed (US + Canada); {len(S)} found in the GRDC catalogue with location and area; {len(B)} basins")
    counts, main_match = {}, None
    for name, (km, ar) in RULES.items():
        M = match(B, S, km, ar)
        counts[name] = M.groupby("region").size()
        if main_match is None:
            main_match = M
        n20 = int((counts[name] >= 20).sum())
        print(f"{name}: {len(M)} basins matched; regions with >= 20 basins: {n20} -> {'GO' if n20 >= 10 else 'NO-GO'}")
    R = pd.DataFrame(counts).reindex(sorted(B.region.unique())).fillna(0).astype(int)
    R.insert(0, "basins", B.groupby("region").size())
    R.index.name = "region"
    R.to_csv(HERE / "fr2_match_regions.csv")
    main_match.to_csv(HERE / "fr2_match.csv", index=False)
    print(R.to_string())
    print(main_match[["dist_km", "area_ratio"]].describe().round(3).to_string())


if __name__ == "__main__":
    main()
