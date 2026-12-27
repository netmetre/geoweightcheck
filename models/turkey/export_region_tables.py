"""Regional tables from which every benchmark check can be recomputed.

usage: python export_region_tables.py OOF_DIR KRIGING_DIR STATIC_PARQUET ANNUAL_PARQUET OUT_DIR
"""
import sys
from pathlib import Path

import pandas as pd
from benchmark_checks import C, M, POLLUTANTS, load

oof, kriging, static, annual, out = map(Path, sys.argv[1:6])
st = pd.read_parquet(static)[["istasyon_id", "il"]]
an = pd.read_parquet(annual)
an = an[an.yil == 2025].merge(st, on="istasyon_id").groupby("il")[["tuik_nufus", "tuik_nufus_yogunlugu"]].first()
w = pd.DataFrame(dict(region=an.index, population_2025=an.tuik_nufus.to_numpy(), density_per_km2=an.tuik_nufus_yogunlugu.to_numpy()))
w["area_km2"] = (w.population_2025 / w.density_per_km2).round(1)
name = {c: ("kriging" if c == "ok" else c) for c in C}
main, year = [], []
for p in POLLUTANTS:
    b = load(oof, kriging, p)
    g = b.groupby("il")
    r = pd.DataFrame(dict(pollutant=p, n=g.size(), stations=g.istasyon_id.nunique(), mean_observed=g.gozlem.mean()))
    e, s = g[C].mean(), b[C].pow(2).groupby(b.il).mean()
    q = b.groupby(["il", "istasyon_id"])[C].mean().groupby("il").mean()
    d = b.dropna(subset=["day_mean"]).groupby("il").day_mean.agg(["mean", "size"])
    for c in C:
        r[f"mae_{name[c]}"], r[f"mse_{name[c]}"], r[f"station_mean_mae_{name[c]}"] = e[c], s[c], q[c]
    r["mae_day_mean"], r["n_day_mean"] = d["mean"], d["size"]
    main.append(r.reset_index().rename(columns={"il": "region"}))
    k = b.groupby([pd.to_datetime(b.tarih).dt.year.rename("year"), "il"])
    y = k[C].mean().rename(columns=name)
    y.insert(0, "n", k.size())
    y.insert(0, "pollutant", p)
    year.append(y.reset_index().rename(columns={"il": "region"}))
out.mkdir(exist_ok=True, parents=True)
w.to_csv(out / "province_population_area.csv", index=False)
pd.concat(main).to_csv(out / "region_scores_full.csv", index=False)
pd.concat(year).to_csv(out / "region_mae_by_year.csv", index=False)
