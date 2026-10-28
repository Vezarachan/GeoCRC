"""R1 FI2: what changed in the Eastern Area (EACC) around 2018? Diagnosis only, no fix.

Per year 2012-2024 for EACC (and CONUS for reference): number of fires, share >= 100 ac, share of fires by
NWCG_REPORTING_AGENCY and by SOURCE_SYSTEM_TYPE / SOURCE_SYSTEM (from the FPA FOD SQLite), and the share of fires with
a missing discovery time. Output: fi2_eacc_diagnosis.csv (long table) and a printed summary.
"""
import sqlite3, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src")); sys.path.insert(0, str(HERE))
import run as R

DB = R.DATA / "fpa_fod_7th" / "sqlite" / "Data" / "FPA_FOD_20260615.sqlite"


def main():
    f = pd.read_parquet(R.DATA / "fod_features.parquet", columns=["FOD_ID", "FIRE_YEAR", "gacc", "large100", "NWCG_REPORTING_AGENCY"])
    f = f[f.FIRE_YEAR.between(2012, 2024)]
    src = pd.read_sql("select FOD_ID, SOURCE_SYSTEM_TYPE, SOURCE_SYSTEM, DISCOVERY_TIME from Fires where FIRE_YEAR >= 2012",
                      sqlite3.connect(DB))
    f = f.merge(src, on="FOD_ID", how="left")
    f["no_time"] = f.DISCOVERY_TIME.isna() | (f.DISCOVERY_TIME.astype(str).str.strip() == "")
    rows = []
    for area, d in (("EACC", f[f.gacc == "EACC"]), ("CONUS", f)):
        g = d.groupby("FIRE_YEAR")
        base = pd.DataFrame({"fires": g.size(), "large_share": g.large100.mean(), "no_discovery_time": g.no_time.mean()})
        rows.append(base.reset_index().melt(id_vars="FIRE_YEAR").assign(area=area, group="totals"))
        for col in ("NWCG_REPORTING_AGENCY", "SOURCE_SYSTEM_TYPE"):
            sh = d.groupby(["FIRE_YEAR", col]).size().unstack(fill_value=0)
            sh = sh.div(sh.sum(1), axis=0)
            rows.append(sh.reset_index().melt(id_vars="FIRE_YEAR").rename(columns={col: "variable"}).assign(area=area, group=col))
        top = d.SOURCE_SYSTEM.value_counts().index[:8]
        sh = d[d.SOURCE_SYSTEM.isin(top)].groupby(["FIRE_YEAR", "SOURCE_SYSTEM"]).size().unstack(fill_value=0)
        sh = sh.div(g.size(), axis=0)
        rows.append(sh.reset_index().melt(id_vars="FIRE_YEAR").rename(columns={"SOURCE_SYSTEM": "variable"}).assign(area=area, group="SOURCE_SYSTEM (top 8)"))
    out = pd.concat(rows, ignore_index=True)[["area", "group", "variable", "FIRE_YEAR", "value"]]
    out.to_csv(HERE / "fi2_eacc_diagnosis.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    e = out[out.area == "EACC"]
    for grp in e.group.unique():
        t = e[e.group == grp].pivot(index="variable", columns="FIRE_YEAR", values="value")
        print(f"\n== EACC {grp}"); print(t.round(3).to_string())


if __name__ == "__main__":
    main()
