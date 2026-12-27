"""Simulated coverage of the percentile interval of the shift in the 13 additional tests.

usage: python reproduce/coverage.py [--output FOLDER]

The observed regions are treated as the population. Each of 1,500 simulated
samples draws as many regions as were observed and computes a 95% interval from
999 resamples. The result is compared with reproduce/expected/robustness.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import geoweightcheck as gw

HERE = Path(__file__).resolve().parent


def coverage(gain, n, seed, samples=1500, draws=999):
    rng, truth, r, hits = np.random.default_rng(seed), gw.shift(gain, n), len(gain), 0
    for _ in range(samples):
        pick = rng.integers(r, size=r)
        d, m = gain[pick], n[pick]
        w = rng.multinomial(r, np.full(r, 1 / r), size=draws).astype(float)
        lo, hi = gw.percentile_interval(w @ (m * d) / (w @ m) - w @ d / r)
        hits += lo <= truth <= hi
    return hits / samples


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--output", type=Path, default=HERE / "output")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data, rows = pd.read_csv(HERE / "data/region_pairs.csv", dtype={"region": str}), []
    for i, (key, part) in enumerate(data.groupby(["network", "pollutant", "period"], sort=False)):
        rows.append(dict(zip(["network", "pollutant", "period"], key), regions=len(part),
                         coverage=coverage(part.gain.to_numpy(), part.n.to_numpy(float), 9000 + i)))
    table = pd.DataFrame(rows)
    table["expected"] = pd.read_csv(HERE / "expected/robustness.csv").cov_pct
    table.to_csv(args.output / "table_coverage.csv", index=False)
    print(table.round(3).to_string(index=False))
    if (table.coverage - table.expected).abs().max() > 0.005:
        sys.exit("Coverage differs from reproduce/expected.")


if __name__ == "__main__":
    main()
