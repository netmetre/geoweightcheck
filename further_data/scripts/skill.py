"""MAE and R2 of the seven methods in the main regions, against the mean of the training folds.

usage: python scripts/skill.py data_tables results/scores results/analysis/skill.csv
Written after the main results were known.
"""
import sys

import pandas as pd

tables, scores, out = sys.argv[1:4]
METHODS = ["linear", "quadratic", "knn", "rf", "extra_trees", "lgbm", "xgb"]
MAIN = [("soil", "state", ["cec", "bulk_density", "water_1500kpa"]), ("ice", "glacier", ["thickness"]),
        ("respiration", "country", ["respiration"]), ("ocean", "square", ["oxygen", "phosphate", "silicate", "nitrate"])]
rows = []
for data, unit, targets in MAIN:
    records = pd.read_csv(f"{tables}/{data}.csv.gz", low_memory=False)
    for target in targets:
        s = pd.read_csv(f"{scores}/{data}__{target}__{unit}.csv")
        e = records[records[target].notna()].merge(s[["region", "fold"]], left_on=unit, right_on="region")
        assert len(e) == s.n.sum()
        mean = {fold: e[target][e.fold != fold].mean() for fold in e.fold.unique()}
        error = e[target] - e.fold.map(mean)
        variance = ((e[target] - e[target].mean()) ** 2).mean()
        rows.append(dict(data=data, target=target, method="training mean", mae_equal=error.abs().groupby(e.region).mean().mean(),
                         mae_pooled=error.abs().mean(), r2_pooled=1 - (error ** 2).mean() / variance))
        for m in METHODS:
            rows.append(dict(data=data, target=target, method=m, mae_equal=s["mae_" + m].mean(),
                             mae_pooled=(s.n * s["mae_" + m]).sum() / s.n.sum(),
                             r2_pooled=1 - (s.n * s["mse_" + m]).sum() / s.n.sum() / variance))
pd.DataFrame(rows).round(4).to_csv(out, index=False)
