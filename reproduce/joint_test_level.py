"""False positive rate of the joint test with the counts and the gains of the air quality benchmark.

usage: python reproduce/joint_test_level.py DATA_FOLDER OUTPUT.csv

The centered errors of each province get a random sign, the same for all models and pollutants. This keeps the
spread by province and the dependence between pairs and pollutants, and it removes any relation between counts
and gains. Spatial clustering is not covered. The run takes a few seconds on four cores.
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AIR = ["mae_" + m for m in ("idw", "kriging", "ridge", "rf", "xgb", "lgbm", "lgbm_idw")]
PAIRS = np.array(list(itertools.combinations(range(7), 2))).T
DRAWS, SAMPLES, PARTS = 999, 400, 4


def part(job):
    data, without_istanbul, seed = job
    full = pd.read_csv(Path(data) / "region_scores_full.csv")
    if without_istanbul:
        full = full[full.region != "İstanbul"]
    names, sets = np.sort(full.region.unique()), []
    for _, x in full.groupby("pollutant"):
        errors = x[AIR].to_numpy(float)
        sets.append((np.searchsorted(names, x.region), x.n.to_numpy(float), errors - errors.mean(0)))
    rng, joint, single = np.random.default_rng([seed, int(without_istanbul)]), [], []
    for _ in range(SAMPLES):
        sign, seen, null = rng.choice([-1., 1.], len(names)), 0, 0
        for i, n, errors in sets:
            f = errors * sign[i][:, None]
            d = f[:, PAIRS[1]] - f[:, PAIRS[0]]
            e, c = d - d.mean(0), n - n.mean()
            w = c[np.argsort(rng.random((DRAWS, len(n))), axis=1)]
            s = np.abs(w @ e) / np.sqrt(w ** 2 @ e ** 2)
            value = np.abs(c @ e) / np.sqrt(c ** 2 @ e ** 2)
            limit = np.sort(np.vstack([s, value]), axis=0)[::-1][int(.05 * (DRAWS + 1)) - 1]
            hit = value >= limit * (1 - 1e-12)
            single.append(hit.mean())
            seen, null = seen + hit.sum(), null + (s >= limit).sum(1)
        joint.append((1 + (null >= seen).sum()) / (DRAWS + 1) <= .05)
    return without_istanbul, np.mean(joint), np.mean(single)


if __name__ == "__main__":
    jobs = [(sys.argv[1], w, s) for w in (False, True) for s in range(PARTS)]
    with ProcessPoolExecutor() as pool:
        r = pd.DataFrame(list(pool.map(part, jobs)), columns=["without_istanbul", "joint_test", "single_test"])
    r = r.groupby("without_istanbul", as_index=False).mean()
    r.insert(1, "data_sets", SAMPLES * PARTS)
    r.to_csv(sys.argv[2], index=False)
