"""Share of orders reversed when the spread of the gains depends on the count.

usage: python reproduce/simulation_ratio_spread.py OUTPUT.csv

Counts are lognormal and gains are normal with standard deviation n**power. Gains and counts are
uncorrelated. The lead of one model is set to a chosen lead ratio in each data set.
"""
import sys

import numpy as np
import pandas as pd

SAMPLES, SEED = 20000, 42


def main(target):
    rows = []
    for regions in (15, 50, 81, 100):
        for cv in (.5, 1, 1.4, 2):
            for power in (-.5, 0, .25, .5):
                rng = np.random.default_rng([SEED, regions, int(10 * cv), int(100 * power) + 100])
                n = np.exp(np.sqrt(np.log1p(cv ** 2)) * rng.standard_normal((SAMPLES, regions)))
                d = n ** power * rng.standard_normal((SAMPLES, regions))
                d -= d.mean(1, keepdims=True)
                chance_sd = d.std(1, ddof=1) * n.std(1) / n.mean(1) / np.sqrt(regions)
                shift = (n * d).sum(1) / n.sum(1)
                for ratio in (1, 2, 3):
                    rows.append((regions, cv, power, ratio, np.mean(shift < -ratio * chance_sd)))
    pd.DataFrame(rows, columns=["regions", "cv", "power", "lead_ratio", "reversed"]).to_csv(target, index=False)


if __name__ == "__main__":
    main(sys.argv[1])
