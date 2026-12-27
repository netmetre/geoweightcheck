"""Similarity of neighboring regions: Moran's I of log counts and of the gains of every model pair.

usage: python reproduce/neighbor_similarity.py SCORES.csv COORDINATES.csv OUTPUT.csv

SCORES has region, n and mae_* columns, and optionally pollutant. COORDINATES has
region, x and y. Each region is compared with its five nearest regions.
"""
import itertools
import sys

import numpy as np
import pandas as pd


def moran(x, near):
    e = x - x.mean()
    return (e[:, None] * e[near]).mean() / (e * e).mean()


def main(scores, coordinates, target):
    d = pd.read_csv(scores).merge(pd.read_csv(coordinates), on="region", validate="many_to_one")
    d["pollutant"] = d.get("pollutant", "DTC")
    models, rows = [c for c in d if c.startswith("mae_") and c != "mae_day_mean"], []
    for name, g in d.groupby("pollutant", sort=False):
        xy = g[["x", "y"]].to_numpy()
        h = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
        np.fill_diagonal(h, np.inf)
        near = np.argsort(h, axis=1)[:, :5]
        gains = [moran((g[b] - g[a]).to_numpy(), near) for a, b in itertools.combinations(models, 2)]
        rows.append((name, len(g), moran(np.log(g.n.to_numpy()), near), min(gains), np.median(gains), max(gains)))
    pd.DataFrame(rows, columns=["pollutant", "regions", "log_count", "gain_min", "gain_median", "gain_max"]).to_csv(target, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:4])
