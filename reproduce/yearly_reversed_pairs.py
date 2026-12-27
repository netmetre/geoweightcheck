"""Pairs of the yearly analysis that change order although their lead ratio is above 2.

usage: python reproduce/yearly_reversed_pairs.py DATA_FOLDER OUTPUT.csv
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import geoweightcheck as gw

MODELS = ["idw", "kriging", "ridge", "rf", "xgb", "lgbm", "lgbm_idw"]


def main(data, target):
    y = pd.read_csv(Path(data) / "region_mae_by_year.csv")
    rng, rows, high, quiet = np.random.default_rng(42), [], 0, 0
    for (pollutant, year), x in y[y.year <= 2025].groupby(["pollutant", "year"]):
        n = x.n.to_numpy(float)
        c, largest = n - n.mean(), n == n.max()
        w = c[np.argsort(rng.random((20000, len(n))), axis=1)]
        for a, b in itertools.combinations(MODELS, 2):
            d = (x[b] - x[a]).to_numpy()
            ratio = abs(d.mean()) / gw.chance_sd(d, n)
            if ratio <= 2:
                continue
            e = d - d.mean()
            s = np.abs(w @ e) / np.sqrt(w ** 2 @ e ** 2)
            p = (1 + (s >= abs(c @ e) / np.sqrt(c ** 2 @ e ** 2) * (1 - 1e-12)).sum()) / 20001
            high, quiet = high + 1, quiet + (p > .05)
            pooled = n @ d / n.sum()
            if np.sign(pooled) != np.sign(d.mean()):
                rows.append((pollutant, year, a, b, ratio, p, d.mean(), pooled, x.region[largest].iloc[0], d[largest][0],
                             n[~largest] @ d[~largest] / n[~largest].sum()))
    pd.DataFrame(rows, columns=["pollutant", "year", "model_a", "model_b", "lead_ratio", "p_shift", "equal", "pooled",
                                "largest_region", "gain_largest", "pooled_without_largest"]).to_csv(target, index=False)
    print(high, "pairs above 2,", quiet, "of them with p above 0.05")


if __name__ == "__main__":
    main(*sys.argv[1:3])
