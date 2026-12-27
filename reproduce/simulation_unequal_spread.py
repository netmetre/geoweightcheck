"""Simulated false positives of three tests of the shift when the spread of the gains depends on the count.

usage: python reproduce/simulation_unequal_spread.py OUTPUT.csv   (a few minutes)

Counts are lognormal as in simulation.py. Gains have mean zero and standard
deviation n**power, so they are uncorrelated with the counts for every power.
Rows with rho = 0.5 add a correlation between the gain and the log count, and
give the power of the tests.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

SEED, SAMPLES, DRAWS = 42, 2000, 499


def tests(rng, n, d):
    r = len(n)
    c, e = n - n.mean(), d - d.mean()
    order = np.argsort(rng.random((DRAWS, r)), axis=1)
    top, null = c @ e, c[order] @ e
    scale, null_scale = np.sqrt((c * c) @ (e * e)), np.sqrt((c * c)[order] @ (e * e))
    p = lambda v, x: (1 + (np.abs(x) >= abs(v)).sum()) / (DRAWS + 1) <= .05
    w = rng.multinomial(r, np.full(r, 1 / r), size=DRAWS).astype(float)
    lo, hi = np.quantile(w @ (n * d) / (w @ n) - w @ d / r, [.025, .975])
    return p(top, null), p(top / scale, null / null_scale), not lo <= 0 <= hi


def cell(setting):
    power, rho, regions, cv = setting
    rng = np.random.default_rng([SEED, int(10 * power + 10), int(10 * rho), regions, int(cv * 10)])
    z = rng.standard_normal((SAMPLES, regions))
    n = np.exp(np.sqrt(np.log1p(cv ** 2)) * z)
    d = n ** power * (rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((SAMPLES, regions)))
    return *setting, *np.mean([tests(rng, a, b) for a, b in zip(n, d)], axis=0)


def main(target):
    settings = [(p, r, k, cv) for p, r in ((-.5, 0), (0, 0), (.5, 0), (0, .5)) for k in (15, 50, 100) for cv in (.5, 1, 2)]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(cell, settings))
    pd.DataFrame(rows, columns=["power", "rho", "regions", "cv", "chance_test", "studentized_test", "percentile_interval"]).to_csv(target, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
