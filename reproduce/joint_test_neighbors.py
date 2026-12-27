"""Joint test of the air quality benchmark when neighboring provinces are not treated as independent.

usage: python reproduce/joint_test_neighbors.py reproduce/data OUTPUT_FOLDER   (needs SciPy)

1. Provinces are merged into 36, 24 or 16 compact blocks by k-means on their coordinates. A block has
   the summed count and the record-weighted errors of its provinces. This is done for 100 random starts,
   and every division is reported.
2. Provinces keep their errors and get the observed counts in the order of a random field that has the
   spatial correlation of the log counts (exponential model with a nugget, maximum likelihood).
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

SEED, STARTS = 42, 100
AIR = ["mae_" + m for m in ("idw", "kriging", "ridge", "rf", "xgb", "lgbm", "lgbm_idw")]
PAIRS = np.array(list(itertools.combinations(range(7), 2))).T


def significant(n, errors, assigned):
    """Observed and random numbers of pairs whose studentized p value is at most 0.05."""
    d = errors[:, PAIRS[1]] - errors[:, PAIRS[0]]
    e, c = d - d.mean(0), n - n.mean()
    w = assigned - assigned.mean(1, keepdims=True)
    s = np.abs(w @ e) / np.sqrt(w ** 2 @ e ** 2)
    value = np.abs(c @ e) / np.sqrt(c ** 2 @ e ** 2)
    limit = np.sort(np.vstack([s, value]), axis=0)[::-1][int(.05 * (len(w) + 1)) - 1]
    return int((value >= limit * (1 - 1e-12)).sum()), (s >= limit).sum(1)


def summary(parts):
    p = lambda seen, null: (1 + (null >= seen).sum()) / (len(null) + 1)
    total = sum(v[0] for v in parts.values()), sum(v[1] for v in parts.values())
    return dict(significant=total[0], expected=total[1].mean(), p=p(*total), **{"p_" + k: p(*v) for k, v in parts.items()})


def field_likelihood(length, nugget, h, z):
    root = np.linalg.cholesky((1 - nugget) * np.exp(-h / length) + nugget * np.eye(len(z)))
    one, y = np.linalg.solve(root, np.ones(len(z))), np.linalg.solve(root, z)
    r = y - one * (one @ y) / (one @ one)
    return len(z) * np.log(r @ r) + 2 * np.log(np.diag(root)).sum()


def main(data, out):
    data, out = Path(data), Path(out)
    full = pd.read_csv(data / "region_scores_full.csv").merge(pd.read_csv(data / "province_coordinates.csv"), on="region")
    names = full.drop_duplicates("region").sort_values("region")
    xy, names = names[["x", "y"]].to_numpy(float), names.region.to_numpy()
    sets = {p: (np.searchsorted(names, x.region), x.n.to_numpy(float), x[AIR].to_numpy()) for p, x in full.groupby("pollutant")}
    rng, rows = np.random.default_rng(SEED), []
    for blocks in (36, 24, 16):
        for start in range(STARTS):
            label, parts = kmeans2(xy, blocks, seed=start, minit="++")[1], {}
            for p, (i, n, errors) in sets.items():
                b = np.unique(label[i], return_inverse=True)[1]
                records = np.bincount(b, n)
                merged = np.column_stack([np.bincount(b, n * e) for e in errors.T]) / records[:, None]
                parts[p] = significant(records, merged, records[np.argsort(rng.random((4999, len(records))), axis=1)])
            rows.append(dict(blocks=blocks, start=start, **summary(parts)))
    merged = pd.DataFrame(rows)
    merged.to_csv(out / "joint_test_merged.csv", index=False)
    h, rng = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1)), np.random.default_rng(SEED)
    normal, parts, fit = rng.standard_normal((20000, len(names))), {}, {}
    for p, (i, n, errors) in sets.items():
        grid = itertools.product((20, 40, 60, 100, 150, 200, 300, 500, 800), (.001, .1, .2, .3, .4, .5, .6, .7, .8, .9))
        length, nugget = min(grid, key=lambda g: field_likelihood(*g, h[np.ix_(i, i)], np.log(n)))
        root = np.linalg.cholesky((1 - nugget) * np.exp(-h / length) + nugget * np.eye(len(names)))
        rank = np.argsort(np.argsort((normal @ root.T)[:, i], axis=1), axis=1)
        parts[p], fit[p] = significant(n, errors, np.sort(n)[rank]), (length, nugget)
    surrogate = summary(parts) | {f"{k}_{p}": v for p, f in fit.items() for k, v in zip(("range_km", "nugget"), f)}
    pd.DataFrame([surrogate]).to_csv(out / "joint_test_spatial_counts.csv", index=False)
    print(merged.groupby("blocks")[["significant", "p", "p_NO2"]].describe(percentiles=[.1, .5, .9]).T.round(3).to_string())
    print((merged.p <= .05).groupby(merged.blocks).mean(), surrogate)


if __name__ == "__main__":
    main(*sys.argv[1:3])
