"""Studentized test after merging neighboring regions into square blocks.

usage: python reproduce/simulation_merged_regions.py OUTPUT.csv

The setting is that of simulation_spatial.py. A block holds the summed count and the
record-weighted gain of its regions. rho is the correlation between log count and gain.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SAMPLES, DRAWS, REGIONS, CV = 2000, 499, 81, 1.4


def rejects(n, d, rng):
    c, e = n - n.mean(), d - d.mean()
    order = np.argsort(rng.random((DRAWS, len(n))), axis=1)
    s = c @ e / np.sqrt((c * c) @ (e * e))
    null = c[order] @ e / np.sqrt((c * c)[order] @ (e * e))
    return (1 + (np.abs(null) >= abs(s)).sum()) / (DRAWS + 1) <= .05


def cell(setting):
    length, rho = setting
    rng = np.random.default_rng([42, int(100 * length), int(100 * rho)])
    hits, size = {k: 0 for k in (0, 6, 5, 4, 3)}, {k: 0 for k in (0, 6, 5, 4, 3)}
    for _ in range(SAMPLES):
        xy = rng.random((REGIONS, 2))
        h = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        root = np.linalg.cholesky(np.exp(-h / length) + 1e-9 * np.eye(REGIONS)) if length else np.eye(REGIONS)
        u = rng.standard_normal(REGIONS)
        v = rho * u + np.sqrt(1 - rho ** 2) * rng.standard_normal(REGIONS)
        n, d = np.exp(np.sqrt(np.log1p(CV ** 2)) * root @ u), root @ v
        for k in hits:
            if k:
                g = (xy * k).astype(int)
                g = np.unique(g[:, 0] * k + g[:, 1], return_inverse=True)[1]
                records = np.bincount(g, n)
                gain = np.bincount(g, n * d) / records
            else:
                records, gain = n, d
            hits[k] += rejects(records, gain, rng)
            size[k] += len(records)
    return [(length, rho, k, size[k] / SAMPLES, hits[k] / SAMPLES) for k in hits]


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        rows = [r for part in pool.map(cell, ((0, 0), (.05, 0), (.1, 0), (.2, 0), (0, .5), (.2, .5))) for r in part]
    pd.DataFrame(rows, columns=["length", "rho", "blocks_per_side", "mean_regions", "studentized_test"]).to_csv(sys.argv[1], index=False)
