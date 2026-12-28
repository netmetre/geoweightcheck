"""Studentized lead ratio, and sensitivity of the joint test to its threshold and error measure.

usage: python reproduce/studentized_ratio.py REPOSITORY_FOLDER OUT_FOLDER   (needs scipy)
Reads the regional scores in the reproduce/data folder of the geoweightcheck repository.

The studentized ratio divides the equal-region gain by sqrt(sum(c**2 * e**2)), the denominator of the
studentized shift statistic S, where c are the centered weights and e the centered gains. The order is
reversed if and only if S is directed against the leader and larger than this ratio. It was tried after
all other results were known, on the same data, and it uses the observed assignment of the counts.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

DATA, OUT = Path(sys.argv[1]) / "reproduce/data", Path(sys.argv[2])
AIR = ["idw", "ridge", "rf", "xgb", "lgbm", "lgbm_idw", "kriging"]
LOGS = ["depth_trend", "linear", "quadratic", "knn", "rf", "extra_trees", "lgbm"]
DRAWS, SEED = 20000, 42


def pair(gain, weight):
    r, w = len(gain), np.asarray(weight, float) / np.sum(weight)
    g, c = gain.mean(), w - 1 / r
    e = gain - g
    plain, robust = e.std(ddof=1) * np.sqrt(c @ c), np.sqrt(c ** 2 @ e ** 2)
    return dict(t=abs(g) / (e.std(ddof=1) / r ** .5), ratio=abs(g) / plain, studentized=abs(g) / robust,
                S=c @ e / robust, reversed=g * (w @ gain) < 0)


def pairs(table, models, weight="n", by=()):
    rows = []
    for key, part in (table.groupby(list(by)) if by else [((), table)]):
        for a, b in itertools.combinations(models, 2):
            rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), model_a=a, model_b=b,
                             **pair((part[b] - part[a]).to_numpy(), part[weight].to_numpy())))
    x = pd.DataFrame(rows)
    assert (((x.S.abs() > x.studentized) & x.reversed) == x.reversed).all()
    return x


def renamed(table, prefix):
    return table[[c for c in table if not c.startswith(("mae_", "mse_"))]].join(
        table.filter(regex="^" + prefix).rename(columns=lambda c: c[len(prefix):]))


full = pd.read_csv(DATA / "region_scores_full.csv")
area = pd.read_csv(DATA / "province_population_area.csv")
full = full.merge(area, on="region")
years = pd.read_csv(DATA / "region_mae_by_year.csv")
years = years[years.year < 2026]
later = pd.read_csv(DATA / "region_pairs.csv")
mae, mse = renamed(full, "mae_"), renamed(full, "mse_")
sets = {"benchmark, MAE": pairs(mae, AIR, by=["pollutant"]),
        "benchmark, squared error": pairs(mse, AIR, by=["pollutant"]),
        "benchmark, population weights": pairs(mae, AIR, "population_2025", ["pollutant"]),
        "benchmark, area weights": pairs(mae, AIR, "area_km2", ["pollutant"]),
        "benchmark, station weights": pairs(mae, AIR, "stations", ["pollutant"]),
        "benchmark, without Istanbul": pairs(mae[mae.region != "İstanbul"], AIR, by=["pollutant"]),
        "single years": pairs(years, AIR, by=["year", "pollutant"]),
        "single years, without Istanbul": pairs(years[years.region != "İstanbul"], AIR, by=["year", "pollutant"])}
assert "İstanbul" in set(mae.region)
for unit in ("well", "formation", "group"):
    x = pd.read_csv(DATA / f"{unit}_scores.csv")
    x["one"] = 1
    for p, label in (("mae_", "MAE"), ("mse_", "squared error")):
        sets[f"sonic logs by {unit}, {label}"] = pairs(renamed(x, p), LOGS)
rows = [dict(zip(("network", "pollutant", "period"), k), **pair(g.gain.to_numpy(), g.n.to_numpy()))
        for k, g in later.groupby(["network", "pollutant", "period"])]
later = pd.DataFrame(rows)
sets["fusion against IDW, other periods, Türkiye"] = later[later.network == "TR"]
sets["fusion against IDW, United States"] = later[later.network == "US"]
later.to_csv(OUT / "studentized_ratio_later_tests.csv", index=False)


def auc(x, r):
    if not 0 < r.sum() < len(r):
        return None
    s, v = x[~r].to_numpy()[:, None], x[r].to_numpy()[None]
    return (s > v).mean() + .5 * (s == v).mean()


rows = []
for name, x in sets.items():
    row = dict(set=name, pairs=len(x), reversed=int(x.reversed.sum()))
    for m, limit in (("ratio", 2), ("studentized", 2), ("t", 1.96)):
        row |= {f"{m}_above_{limit}": int((x[m] > limit).sum()), f"{m}_above_{limit}_reversed": int(x.reversed[x[m] > limit].sum()),
                f"auc_{m}": auc(x[m], x.reversed)}
    row |= dict(expected_ratio=norm.sf(x.ratio).sum(), expected_studentized=norm.sf(x.studentized).sum(),
                highest_ratio_reversed=x.ratio[x.reversed].max(), highest_studentized_reversed=x.studentized[x.reversed].max(),
                S_above_2=int((x.S.abs() > 2).sum()))
    rows.append(row)
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "studentized_ratio.csv", index=False)
y = sets["single years"]
y[(y.ratio > 2) & y.reversed].to_csv(OUT / "studentized_ratio_five_pairs.csv", index=False)

# Simulations: the lead is set to 2 times each denominator. Counts are lognormal.
sims = []
for regions in (15, 50, 81):
    for cv in (.65, 1.4):
        for kind, value in (("spread", -.5), ("spread", 0), ("spread", .5), ("related", .1), ("related", .2), ("related", .3)):
            rng = np.random.default_rng([SEED, regions, int(100 * cv), int(100 * value) + 100, kind == "spread"])
            z = rng.standard_normal((DRAWS, regions))
            n = np.exp(np.sqrt(np.log1p(cv ** 2)) * z)
            d = rng.standard_normal((DRAWS, regions))
            d = n ** value * d if kind == "spread" else -value * z + np.sqrt(1 - value ** 2) * d
            e = d - d.mean(1, keepdims=True)
            c = n / n.sum(1, keepdims=True) - 1 / regions
            shift = (c * e).sum(1)
            plain, robust = e.std(1, ddof=1) * np.sqrt((c ** 2).sum(1)), np.sqrt((c ** 2 * e ** 2).sum(1))
            sims.append(dict(regions=regions, cv=cv, case=kind, value=value, reversed_ratio_2=np.mean(shift < -2 * plain),
                             reversed_studentized_2=np.mean(shift < -2 * robust)))
sims = pd.DataFrame(sims)
sims.to_csv(OUT / "studentized_ratio_simulated.csv", index=False)


def joint(table, models=AIR):
    """Joint test at several thresholds and with the mean of S squared, which needs no threshold."""
    rng, null = np.random.default_rng(SEED), []
    for _, part in table.groupby("pollutant", sort=False):
        x, n = part[models].to_numpy(), part.n.to_numpy(float)
        c = n / n.sum() - 1 / len(n)
        e = np.stack([x[:, b] - x[:, a] for a, b in itertools.combinations(range(len(models)), 2)], 1)
        e -= e.mean(0)
        w = np.vstack([c, c[np.argsort(rng.random((DRAWS, len(n))), axis=1)]])
        null.append(np.abs(w @ e / np.sqrt(w ** 2 @ e ** 2)))
    s = np.hstack(null)
    p = np.stack([(DRAWS + 1 - np.searchsorted(np.sort(v), v * (1 - 1e-12))) / (DRAWS + 1) for v in s.T], 1)
    out = {}
    for a in (.01, .02, .05, .1, .2):
        k = (p <= a).sum(1)
        out |= {f"shifts_{a}": int(k[0]), f"p_{a}": np.mean(k >= k[0])}
    m = (s ** 2).mean(1)
    return out | {"p_no_threshold": np.mean(m >= m[0] * (1 - 1e-12))}


log = [dict(set="MAE", **joint(mae)), dict(set="squared error", **joint(mse)),
       dict(set="MAE, without IDW and kriging", **joint(mae, AIR[1:6])),
       dict(set="MAE, without Istanbul", **joint(mae[mae.region != "İstanbul"]))]
log += [dict(set=f"MAE, {y}", **joint(g)) for y, g in years.groupby("year")]
log = pd.DataFrame(log)
log.to_csv(OUT / "joint_test_choices.csv", index=False)
if __name__ == "__main__":
    pd.set_option("display.width", 250, "display.max_columns", 50)
    print(summary.round(3).to_string(), y[(y.ratio > 2) & y.reversed].round(2).to_string(), later.round(2).to_string(), sims.round(3).to_string(), log.round(4).to_string(), sep="\n\n")
