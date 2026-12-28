"""Count reversed pairs in the four further public data sets with the functions of the package.

usage: python reproduce/further_data.py OUTPUT_FOLDER

Reads further_data/results/scores and writes table_further_data.csv: pairs, reversed pairs and pairs
above the limits of the lead ratio, the studentized ratio and the t statistic, for the main regions and
MAE. reproduce.py compares the counts with further_data/results/analysis, which came from other code.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import geoweightcheck as gw

RESULTS = Path(__file__).resolve().parents[1] / "further_data/results"
METHODS = ["linear", "quadratic", "knn", "rf", "extra_trees", "lgbm", "xgb"]
MAIN = {"soil": "state", "ice": "glacier", "respiration": "country", "ocean": "square"}


def table():
    rows = []
    for data, unit in MAIN.items():
        count = dict(data=data, targets=0, pairs=0, reversed=0)
        count |= {f"above_{k}{end}": 0 for k in ("lambda", "lambda_s", "t") for end in ("", "_reversed")}
        for file in sorted((RESULTS / "scores").glob(f"{data}__*__{unit}.csv")):
            scores = pd.read_csv(file)
            n = scores.n.to_numpy(float)
            count["targets"] += 1
            for a, b in itertools.combinations(METHODS, 2):
                gain = (scores[f"mae_{b}"] - scores[f"mae_{a}"]).to_numpy()
                equal, pooled = gw.weighted_gain(gain, n, 0), gw.weighted_gain(gain, n, 1)
                robust = np.sqrt(((n - n.mean()) ** 2 * (gain - equal) ** 2).sum()) / n.sum()
                measures = {"lambda": (abs(equal) / gw.chance_sd(gain, n), 2), "lambda_s": (abs(equal) / robust, 2),
                            "t": (abs(equal) / (gain.std(ddof=1) / len(n) ** .5), 1.96)}
                count["pairs"] += 1
                count["reversed"] += int(equal * pooled < 0)
                for k, (value, limit) in measures.items():
                    count[f"above_{k}"] += int(value > limit)
                    count[f"above_{k}_reversed"] += int(value > limit and equal * pooled < 0)
        rows.append(count)
    return pd.DataFrame(rows)


def expected():
    """The same counts in the stored analysis."""
    x = pd.read_csv(RESULTS / "analysis/totals_by_data.csv")
    x = x[(x.level == "primary") & (x.error == "mae") & (x.dropped == "none")]
    return x.set_index("data").loc[list(MAIN)].reset_index()


if __name__ == "__main__":
    out = table()
    out.to_csv(Path(sys.argv[1]) / "table_further_data.csv", index=False)
    print(out.to_string(index=False))
