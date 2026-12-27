"""Share of orders that change when counts and gains are related.

usage: python reproduce/simulation_related_counts.py OUTPUT.csv

Counts are lognormal with a coefficient of variation of 1.4. rho is the correlation of
the gain with the logarithm of the count, directed against the leader under equal weights.
"""
import sys

import numpy as np
import pandas as pd

rng, rows, SAMPLES = np.random.default_rng(42), [], 20000
for regions in (50, 81):
    for rho in (0, .1, .2, .3, .5):
        z = rng.standard_normal((SAMPLES, regions))
        n = np.exp(np.sqrt(np.log1p(1.4 ** 2)) * z)
        d = -rho * z + np.sqrt(1 - rho ** 2) * rng.standard_normal((SAMPLES, regions))
        d -= d.mean(1, keepdims=True)
        sd = d.std(1, ddof=1) * n.std(1) / n.mean(1) / np.sqrt(regions)
        shift = (n * d).sum(1) / n.sum(1)
        rows += [(regions, rho, k, np.mean(shift < -k * sd)) for k in (1, 2, 3, 4)]
pd.DataFrame(rows, columns=["regions", "rho", "lead_ratio", "share_changing_order"]).to_csv(sys.argv[1], index=False)
