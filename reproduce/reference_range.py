"""Observed reversals against their range under random assignment, for each of the 16 comparisons of the paper.

usage: python reproduce/reference_range.py OUTPUT_FOLDER

Four pollutants (provinces), sonic logs by well, formation and group, and nine targets in four further
data sets. Each has seven methods and 21 pairs. Writes table_reference_range.csv for MAE and squared
error. The range holds the 2.5th to 97.5th percentile over 20,000 assignments of the observed record
counts to regions, shared by all pairs.

table_reference_total.csv has the sum over all comparisons and over subsets. There, provinces, states and
squares keep the same assignment in all targets of a data set, so the dependence between targets is part
of the reference. The three rows for sonic logs use the same predictions but have different regions, so
one subset keeps the wells only. One row replaces the states, glaciers, countries and squares by the other
regional units of the further data (counties, surveys, studies and cruises). P values are one-sided. Spatial
clustering of counts is not covered.

table_best_method.csv counts the comparisons in which the best method changes with the average. Methods within
0.1% of the lowest error are tied, and a change means that the two averages have no best method in common.
It is run by reproduce.py.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from further_data import MAIN, METHODS, RESULTS

DATA = Path(__file__).resolve().parent / "data"
AIR = ["idw", "kriging", "ridge", "rf", "xgb", "lgbm", "lgbm_idw"]
LOGS = ["depth_trend", "linear", "quadratic", "knn", "rf", "extra_trees", "lgbm"]
OTHER = {"soil": "county", "ice": "survey", "respiration": "study", "ocean": "cruise"}
TIE = .001
DRAWS, SEED, STEP = 20000, 42, 2000


def comparisons(units=MAIN):
    air = pd.read_csv(DATA / "region_scores_full.csv")
    for pollutant in ("PM10", "NO2", "SO2", "O3"):
        yield "air quality", pollutant, air[air.pollutant == pollutant], AIR
    for unit in ("well", "formation", "group"):
        yield "sonic logs", unit, pd.read_csv(DATA / f"{unit}_scores.csv"), LOGS
    for data, unit in units.items():
        for file in sorted((RESULTS / "scores").glob(f"{data}__*__{unit}.csv")):
            yield data, file.stem.split("__")[1], pd.read_csv(file), METHODS


def reference(scores, columns):
    x, n = scores[columns].to_numpy(), scores.n.to_numpy(float)
    gain = np.stack([x[:, b] - x[:, a] for a, b in itertools.combinations(range(len(columns)), 2)], 1)
    equal, rng, counts = gain.mean(0), np.random.default_rng(SEED), []
    for _ in range(DRAWS // STEP):
        permuted = n[np.argsort(rng.random((STEP, len(n))), axis=1)]
        counts.append(((permuted @ gain) * equal < 0).sum(1))
    counts = np.concatenate(counts)
    low, high = np.quantile(counts, [.025, .975])
    return dict(regions=len(n), pairs=gain.shape[1], reversed=int(((n @ gain) * equal < 0).sum()), expected=counts.mean(),
                low=low, high=high)


def assignments(error, units=MAIN):
    """Errors, counts and random orders of the counts per comparison. Targets of one data set share the orders."""
    rng, keys = np.random.default_rng(SEED), {}
    for data, target, scores, models in comparisons(units):
        x, n = scores[[f"{error}_{m}" for m in models]].to_numpy(), scores.n.to_numpy(float)
        own = keys.setdefault((data, target) if data == "sonic logs" else data, {})
        for region in scores.region:
            if region not in own:
                own[region] = rng.random(DRAWS, dtype=np.float32)
        order = np.argsort(np.stack([own[region] for region in scores.region], 1), axis=1)
        yield data, target, x, n, order


def total_counts(error, units=MAIN):
    """Observed reversals and their number under each assignment, per comparison."""
    out = []
    for data, target, x, n, order in assignments(error, units):
        gain = np.stack([x[:, b] - x[:, a] for a, b in itertools.combinations(range(x.shape[1]), 2)], 1)
        equal = gain.mean(0)
        counts = np.concatenate([((n[part] @ gain) * equal < 0).sum(1) for part in np.array_split(order, DRAWS // STEP)])
        out.append((data, target, gain.shape[1], int(((n @ gain) * equal < 0).sum()), counts))
    return out


def best_changes(error, units=MAIN):
    """Whether the best method changes with the average, observed and under each assignment, per comparison."""
    out = []
    for data, target, x, n, order in assignments(error, units):
        best = x.mean(0) <= x.mean(0).min() * (1 + TIE)

        def changed(counts):
            pooled = counts @ x / n.sum()
            return ~((pooled <= pooled.min(-1, keepdims=True) * (1 + TIE)) & best).any(-1)

        out.append((data, target, bool(changed(n)), np.concatenate([changed(n[part]) for part in np.array_split(order, DRAWS // STEP)])))
    return out


def best_method():
    rows = []
    for name, units in (("main regions", MAIN), ("other regions", OTHER)):
        for error in ("mae", "mse"):
            every = best_changes(error, units)
            for group, part in (("air quality", [c for c in every if c[0] == "air quality"]), ("further data", [c for c in every if c[0] in MAIN])):
                if group == "air quality" and units is OTHER:
                    continue
                seen, counts = sum(c[2] for c in part), sum(c[3].astype(int) for c in part)
                rows.append(dict(data=group, regions=name, error=error, targets=len(part), changed=seen, expected=counts.mean(),
                                 p=(1 + (counts >= seen).sum()) / (DRAWS + 1), changed_targets=" ".join(c[1] for c in part if c[2])))
    return pd.DataFrame(rows)


def totals():
    rows = []
    for error in ("mae", "mse"):
        every = total_counts(error)
        subsets = {"all comparisons": every, "sonic logs by well only": [c for c in every if c[1] not in ("formation", "group")]}
        subsets |= {f"without {data}": [c for c in every if c[0] != data] for data in dict.fromkeys(c[0] for c in every)}
        subsets["other regional units"] = total_counts(error, OTHER)
        for name, part in subsets.items():
            seen, counts = sum(c[3] for c in part), sum(c[4] for c in part)
            low, high = np.quantile(counts, [.025, .975])
            rows.append(dict(error=error, comparisons=name, pairs=sum(c[2] for c in part), reversed=seen, expected=counts.mean(),
                             low=low, high=high, p=(1 + (counts >= seen).sum()) / (DRAWS + 1)))
    return pd.DataFrame(rows)


def table():
    return pd.DataFrame([dict(data=data, target=target, error=error, **reference(scores, [f"{error}_{m}" for m in models]))
                         for error in ("mae", "mse") for data, target, scores, models in comparisons()])


if __name__ == "__main__":
    out = table()
    out.to_csv(Path(sys.argv[1]) / "table_reference_range.csv", index=False)
    print(out.round(2).to_string(index=False))
    inside = (out.reversed >= out.low) & (out.reversed <= out.high)
    together = totals()
    together.to_csv(Path(sys.argv[1]) / "table_reference_total.csv", index=False)
    print(together.round(4).to_string(index=False))
    best = best_method()
    best.to_csv(Path(sys.argv[1]) / "table_best_method.csv", index=False)
    print(best.round(4).to_string(index=False))
    print(f"{int(inside.sum())} of {len(out)} inside the range")
