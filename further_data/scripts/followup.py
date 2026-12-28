"""Checks added after the main results of analyze.py were known (post hoc).

usage: python followup.py SCORE_FOLDER TABLE_FOLDER OUT_FOLDER
Combined random reference with assignments shared by region name, change of the best method,
the pairs that failed above a limit, similarity of neighboring regions and a table of errors.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import LIMITS, METHODS, PRIMARY, gains, measures

scores, tables, out = map(Path, sys.argv[1:4])
DRAWS = 20000
files = [f for f in sorted(scores.glob("*.csv")) if "by_year" not in f.name]
parts = {f.stem: pd.read_csv(f) for f in files}

# 1. Random reference for all benchmarks of a level, each region keeps its random key in every benchmark of the same unit
rows, best = [], []
rng = np.random.default_rng(42)
keys = {}
levels = list(itertools.product(("mae", "mse"), ("primary", "second")))
total = {k: {m: np.zeros(DRAWS) for m in ["reversed", "best_changes", *LIMITS]} for k in levels}
seen = {k: dict.fromkeys(["reversed", "best_changes", *LIMITS], 0) for k in levels}
for error, (name, s) in itertools.product(("mae", "mse"), parts.items()):
    data, target, unit = name.split("__")
    level = (error, "primary" if unit in PRIMARY else "second")
    x, n = s[[f"{error}_{m}" for m in METHODS]].to_numpy(), s.n.to_numpy(float)
    d = gains(x)
    m = measures(d, n)
    store = keys.setdefault(unit, {})
    for r in s.region.astype(str):
        if r not in store:
            store[r] = rng.random(DRAWS, dtype=np.float32)
    order = np.argsort(np.stack([store[r] for r in s.region.astype(str)], 1), axis=1)
    w = (n / n.sum())[order]
    rev = (w @ d) * m["gain_equal"] < 0
    lead_equal = x.mean(0).argmin()
    changes = (w @ x).argmin(1) != lead_equal
    changed = (n @ x).argmin() != lead_equal
    total[level]["reversed"] += rev.sum(1)
    seen[level]["reversed"] += m["reversed"].sum()
    total[level]["best_changes"] += changes
    seen[level]["best_changes"] += changed
    for k, v in LIMITS.items():
        total[level][k] += rev[:, m[k] > v].sum(1)
        seen[level][k] += (m["reversed"] & (m[k] > v)).sum()
    e = x.mean(0)
    p = n @ x / n.sum()
    best.append(dict(error=error, level=level[1], data=data, target=target, unit=unit, best_equal=METHODS[lead_equal], best_pooled=METHODS[p.argmin()],
                     changed=changed, share_random=changes.mean(), **{f"equal_{k}": v for k, v in zip(METHODS, e)}, **{f"pooled_{k}": v for k, v in zip(METHODS, p)}))
for level in total:
    for k in total[level]:
        v = total[level][k]
        rows.append(dict(error=level[0], level=level[1], outcome=k if k in ("reversed", "best_changes") else f"reversed above {k} limit", observed=seen[level][k], random_mean=v.mean(),
                         random_low=np.quantile(v, .025), random_high=np.quantile(v, .975), p=(1 + (v >= seen[level][k]).sum()) / (DRAWS + 1)))
pd.DataFrame(rows).round(4).to_csv(out / "combined_reference.csv", index=False)
pd.DataFrame(best).round(4).to_csv(out / "best_method.csv", index=False)

# 2. Pairs reversed above a limit
q = pd.read_csv(out / "pairs.csv")
fail = q[q.reversed & ((q["lambda"] > 2) | (q.lambda_s > 2) | (q.t > 1.96))]
fail.sort_values(["dropped", "error", "level", "data"]).assign(pooled_lead_percent=lambda f: f.lead_percent * (f.gain_pooled / f.gain_equal).abs()).to_csv(out / "failures.csv", index=False)


# 3. Moran's I over the five nearest regions for the log counts and the gains
def moran(v, near):
    z = v - v.mean()
    return float((z[:, None] * z[near]).mean() / (z ** 2).mean())


place = {}
o = pd.read_csv(tables / "ocean.csv.gz", usecols=["square"]).square.unique()
place["square"] = pd.DataFrame([[float(a) for a in s.split("_")] for s in o], index=o, columns=["lat", "lon"]) + 5
i = pd.read_csv(tables / "ice_places.csv", index_col=0)
place["glacier"] = i
place["state"] = pd.read_csv(tables / "state_places.csv", index_col=0)
rows = []
for name, s in parts.items():
    unit = name.split("__")[2]
    if unit not in place:
        continue
    xy = np.radians(place[unit].loc[s.region.astype(str)].to_numpy())
    u = np.stack([np.cos(xy[:, 0]) * np.cos(xy[:, 1]), np.cos(xy[:, 0]) * np.sin(xy[:, 1]), np.sin(xy[:, 0])], 1)
    near = np.argsort(-(u @ u.T) + 9 * np.eye(len(u)), axis=1)[:, :5]
    d = gains(s[[f"mae_{m}" for m in METHODS]].to_numpy())
    g = [moran(v, near) for v in d.T]
    rows.append(dict(benchmark=name, regions=len(s), log_counts=moran(np.log(s.n.to_numpy()), near), gains_median=np.median(g), gains_max=max(g)))
pd.DataFrame(rows).round(3).to_csv(out / "neighbor_similarity.csv", index=False)

# 4. What the lead ratio adds to a t test, and reversals among equally many top pairs
q = q[(q.error == "mae") & (q.dropped == "none")]
rows = []
for level, g in list(q.groupby("level")) + [("primary and second", q[q.level != "single years"])]:
    between = g[(g.t > 1.96) & (g["lambda"] <= 2)]
    k = int((g["lambda"] > 2).sum())
    row = dict(level=level, pairs=len(g), t_above_ratio_not=len(between), t_above_ratio_not_reversed=int(between.reversed.sum()),
               t_above_ratio_not_expected=between.share_random.sum(), largest_t_reversed=g.t[g.reversed].max(), top=k)
    for c in ("lead_percent", "t", "lambda", "lambda_s"):
        row[f"reversed_in_top_{c}"] = int(g.nlargest(k, c).reversed.sum())
    rows.append(row)
pd.DataFrame(rows).round(3).to_csv(out / "ratio_against_t.csv", index=False)

# 5. Calibration of the normal formula over all pairs of the primary and second benchmarks
g = q[q.level != "single years"]
band = pd.cut(g["lambda"], [0, .5, 1, 1.5, 2, np.inf], right=True)
from scipy.stats import norm
cal = g.assign(formula=norm.sf(g["lambda"]), band=band.astype(str)).groupby("band").agg(pairs=("reversed", "size"), reversed=("reversed", "sum"), formula=("formula", "sum"), random=("share_random", "sum"))
cal.round(2).to_csv(out / "calibration.csv")
