"""Effect of spatial correlation on order changes and on the studentized test.

usage: python reproduce/simulation_spatial.py OUTPUT.csv   (a few seconds)

Regions are 81 random points in a unit square. Log counts and gains are
independent Gaussian fields with correlation exp(-distance / length). A length of
zero means no spatial correlation. Counts have a coefficient of variation near 1.4.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from statistics import NormalDist

import numpy as np
import pandas as pd

SEED, SAMPLES, DRAWS, REGIONS, CV = 42, 4000, 499, 81, 1.4


def cell(length):
    rng = np.random.default_rng([SEED, int(100 * length)])
    reject, change, z = 0, [], []
    for _ in range(SAMPLES):
        xy = rng.random((REGIONS, 2))
        h = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        root = np.linalg.cholesky(np.exp(-h / length) + 1e-9 * np.eye(REGIONS)) if length else np.eye(REGIONS)
        n = np.exp(np.sqrt(np.log1p(CV ** 2)) * root @ rng.standard_normal(REGIONS))
        d = root @ rng.standard_normal(REGIONS)
        c, e = n - n.mean(), d - d.mean()
        order = np.argsort(rng.random((DRAWS, REGIONS)), axis=1)
        s = c @ e / np.sqrt((c * c) @ (e * e))
        null = c[order] @ e / np.sqrt((c * c)[order] @ (e * e))
        reject += (1 + (np.abs(null) >= abs(s)).sum()) / (DRAWS + 1) <= .05
        z.append(c @ e / (n.sum()) / (d.std(ddof=1) * c.std() / n.mean() / np.sqrt(REGIONS)))
    z = np.array(z)
    return [(length, reject / SAMPLES, ratio, np.mean(z < -ratio), NormalDist().cdf(-ratio)) for ratio in (.5, 1, 2, 3)]


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(cell, (0, .05, .1, .2)) for r in part]
    pd.DataFrame(rows, columns=["length", "studentized_test", "lead_ratio", "share_changing_order", "normal_formula"]).to_csv(sys.argv[1], index=False)
