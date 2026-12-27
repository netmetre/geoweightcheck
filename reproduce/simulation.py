"""Simulated probability that chance changes the order of two models.

usage: python reproduce/simulation.py OUTPUT_FOLDER   (a few seconds)

Record counts are lognormal with coefficient of variation cv and independent of
the regional gains, which are normal. The share of samples in which the order
changes is compared with the normal approximation. The results can be compared
with reproduce/expected/simulated_order_changes.csv.
"""
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

SEED = 42


def sample(rng, size, regions, cv):
    z = rng.standard_normal((size, regions))
    return np.exp(np.sqrt(np.log1p(cv ** 2)) * z), rng.standard_normal((size, regions))


def chance_sd(d, n):
    """Standard deviation of the shift when counts are assigned to regions at random."""
    r = d.shape[-1]
    n_eff = n.sum(-1) ** 2 / (n ** 2).sum(-1)
    return d.std(-1, ddof=1) * np.sqrt(1 / n_eff - 1 / r)


def order_changes(size=200000):
    rows, phi = [], np.vectorize(NormalDist().cdf)
    for regions in (15, 50, 100):
        for cv in (.5, 1, 2):
            rng = np.random.default_rng([SEED, regions, int(cv * 10)])
            n, d = sample(rng, size // 10, regions, cv)
            d -= d.mean(1, keepdims=True)
            shift, sd = (n * d).sum(1) / n.sum(1), chance_sd(d, n)
            for ratio in (0, .25, .5, 1, 1.5, 2, 3):
                rows.append((regions, cv, ratio, np.mean(shift < -ratio * sd), float(phi(-ratio))))
    return pd.DataFrame(rows, columns=["regions", "cv", "lead_over_chance_sd", "share_changing_order", "normal_formula"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    order_changes().to_csv(out / "simulated_order_changes.csv", index=False)
