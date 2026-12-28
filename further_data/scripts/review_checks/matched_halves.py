"""Lead ratio, t and lead in percent at equal numbers of pairs, as guides to other data.

A measure from one half of the regions (or from one year) is compared with a reversal in the other half
(or in the next year). For each measure, the same number of pairs is taken as have a lead ratio above 2.
Post hoc, from an independent review.

usage: python scripts/review_checks/matched_halves.py REPOSITORY_FOLDER
"""
import glob
import itertools
import sys

import numpy as np
import pandas as pd

root = sys.argv[1]
sys.path.insert(0, root + "/further_data/scripts")
from analyze import METHODS, PAIRS, gains, measures

KEYS = ("lambda", "t", "lead")


def lead(x, m, pairs):
    return 200 * abs(m["gain_equal"]) / np.array([(x[:, i] + x[:, j]).mean() for i, j in pairs])


def report(name, a, v):
    n = int((a["lambda"] > 2).sum())
    print(name, "| all", len(v), int(v.sum()), "| above ratio 2:", n, "| reversed among as many top pairs:",
          {k: int(v[np.argsort(-a[k], kind="stable")[:n]].sum()) for k in KEYS})


every, seen = {k: [] for k in KEYS}, []
for f in sorted(glob.glob(root + "/further_data/results/scores/*.csv")):
    if f.split("__")[2][:-4] not in ("state", "glacier", "country", "square") or "by_year" in f:
        continue
    s = pd.read_csv(f)
    x, n = s[["mae_" + m for m in METHODS]].to_numpy(), s.n.to_numpy(float)
    d, rng, a, v = gains(x), np.random.default_rng(42), {k: [] for k in KEYS}, []
    for _ in range(200):
        h = rng.permutation(len(n))
        p, q = h[:len(n) // 2], h[len(n) // 2:]
        m = measures(d[p], n[p])
        m["lead"] = lead(x[p], m, PAIRS)
        for k in KEYS:
            a[k].append(m[k])
        v.append(measures(d[q], n[q])["reversed"])
    a, v = {k: np.concatenate(w) for k, w in a.items()}, np.concatenate(v)
    report("halves " + f.split("/")[-1][:-4], a, v)
    for k in KEYS:
        every[k].append(a[k])
    seen.append(v)
report("halves ALL", {k: np.concatenate(w) for k, w in every.items()}, np.concatenate(seen))
y = pd.read_csv(root + "/reproduce/data/region_mae_by_year.csv")
M = ["idw", "ridge", "rf", "xgb", "lgbm", "lgbm_idw", "kriging"]
a, v = {k: [] for k in KEYS}, []
for _, g in y[y.year < 2026].groupby("pollutant"):
    z = {}
    for year, s in g.dropna(subset=M).groupby("year"):
        x = s[M].to_numpy()
        z[year] = measures(gains(x), s.n.to_numpy(float))
        z[year]["lead"] = lead(x, z[year], PAIRS)
    for year in z:
        if year + 1 in z:
            for k in KEYS:
                a[k].append(z[year][k])
            v.append(z[year + 1]["reversed"])
report("Turkey, year to next year", {k: np.concatenate(w) for k, w in a.items()}, np.concatenate(v))
