"""Post hoc check: do more pairs reverse than expected under other random references?

    python scripts/review_checks/reference_checks.py results/scores data_tables

free     record counts assigned to regions at random
spatial  counts assigned at random but clustered in space about as much as the real log counts
         (exponential covariance over regions with coordinates; countries are assigned freely)
signs    counts kept in place, each region's deviation from the mean gain given a random sign
Adapted from the scripts of the second independent review. Primary region units only.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["linear", "quadratic", "knn", "rf", "extra_trees", "lgbm", "xgb"]
PAIRS = list(itertools.combinations(range(len(MODELS)), 2))
PRIMARY = ("state", "glacier", "country", "square")
RANGES_KM = (1, 3, 10, 30, 60, 100, 200, 300, 500, 800, 1200, 2000, 3000, 5000)
DRAWS = 3000


def read_places(tables):
    squares = pd.read_csv(tables / "ocean.csv.gz", usecols=["square"]).square.unique()
    centers = [[float(v) + 5 for v in s.split("_")] for s in squares]
    return {
        "square": pd.DataFrame(centers, index=squares),
        "glacier": pd.read_csv(tables / "ice_places.csv", index_col=0),
        "state": pd.read_csv(tables / "state_places.csv", index_col=0),
    }


def distances_km(places):
    lat, lon = np.radians(places.to_numpy()).T
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    return 6371 * np.arccos(np.clip(xyz @ xyz.T, -1, 1))


def ranks(values):
    return np.argsort(np.argsort(values, axis=1), axis=1)


def moran(values, near):
    z = values - values.mean(-1, keepdims=True)
    return (z[..., None] * z[..., near]).mean((-1, -2)) / (z**2).mean(-1)


def clustered_field(noise, dist, largest, index):
    """Smooth the noise until the assigned log counts are as clustered as the real ones."""
    own = dist[np.ix_(index, index)] + np.eye(len(index)) * 1e9
    near = np.argsort(own, axis=1)[:, :5]
    logs = np.log(largest.n.to_numpy())
    target = moran(logs, near)
    for length in RANGES_KM:
        root = np.linalg.cholesky(np.exp(-dist / length) + 1e-6 * np.eye(len(dist)))
        field = noise @ root.T
        reached = moran(np.sort(logs)[ranks(field[:300][:, index])], near).mean()
        if reached >= target:
            break
    return field, length, target, reached


def main(scores, tables):
    rng = np.random.default_rng(3)
    places = read_places(tables)
    data = {}
    for path in sorted(scores.glob("*.csv")):
        parts = path.stem.split("__")
        if len(parts) == 3 and parts[2] in PRIMARY:
            data.setdefault(parts[2], {})[parts[1]] = pd.read_csv(path, dtype={"region": str})

    observed, drawn = {}, {}
    for unit, tests in data.items():
        names = sorted(set().union(*(set(s.region) for s in tests.values())))
        position = {name: i for i, name in enumerate(names)}
        noise = rng.standard_normal((DRAWS, len(names)))
        signs = rng.choice([-1.0, 1.0], (DRAWS, len(names)))
        spatial = noise
        if unit in places:
            largest = max(tests.values(), key=len)
            index = [position[r] for r in largest.region]
            dist = distances_km(places[unit].loc[names])
            spatial, length, target, reached = clustered_field(noise, dist, largest, index)
            print(f"{unit}: Moran I of log counts {target:.2f}, reached {reached:.2f} at {length} km")
        for score in tests.values():
            index = [position[r] for r in score.region]
            n = score.n.to_numpy(float)
            weight = n / n.sum() - 1 / len(n)
            for error in ("mae", "mse"):
                x = score[[f"{error}_{m}" for m in MODELS]].to_numpy()
                d = np.array([x[:, b] - x[:, a] for a, b in PAIRS]).T
                gain = d.mean(0)
                rest = d - gain
                key = (error, unit)
                observed[key] = observed.get(key, 0) + int(((n @ d) * gain < 0).sum())
                shifts = {
                    "free": np.sort(weight)[ranks(noise[:, index])] @ rest,
                    "spatial": np.sort(weight)[ranks(spatial[:, index])] @ rest,
                    "signs": (signs[:, index] * weight) @ rest,
                }
                for kind, shift in shifts.items():
                    count = ((shift + gain) * gain < 0).sum(1)
                    drawn[kind, *key] = drawn.get((kind, *key), 0) + count

    for error in ("mae", "mse"):
        for kind in ("free", "spatial", "signs"):
            for label, units in [("all", list(data))] + [(f"without {u}", [v for v in data if v != u]) for u in data]:
                total = sum(observed[error, u] for u in units)
                null = sum(drawn[kind, error, u] for u in units)
                low, high = np.quantile(null, [0.025, 0.975])
                p = (1 + (null >= total).sum()) / (DRAWS + 1)
                print(f"{error} {kind:8s}{label:18s}{total:3d} reversed, {null.mean():.1f} expected ({low:.0f} to {high:.0f}), p = {p:.3f}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
