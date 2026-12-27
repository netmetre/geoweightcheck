"""Withheld-well errors of seven methods for sonic log prediction (FORCE 2020 data).

usage: python well_logs.py train.csv OUT.csv
The input is train.csv from lithology_competition/data/train.zip of the FORCE 2020 repository.
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

SEED = 42
X = ["TVD", "GR", "RHOB", "NPHI", "LOG_RDEP"]


def methods():
    forest = dict(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
    return {
        "depth_trend": (["TVD"], LinearRegression()),
        "linear": (X, LinearRegression()),
        "quadratic": (X, make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(1.0))),
        "knn": (X, make_pipeline(StandardScaler(), KNeighborsRegressor(50, weights="distance", n_jobs=-1))),
        "rf": (X, RandomForestRegressor(**forest)),
        "extra_trees": (X, ExtraTreesRegressor(**forest)),
        "lgbm": (X, lgb.LGBMRegressor(n_estimators=500, learning_rate=.05, num_leaves=31, min_child_samples=100, random_state=SEED, n_jobs=-1, verbose=-1)),
    }


def main(source, target):
    d = pd.read_csv(source, sep=";", usecols=["WELL", "DEPTH_MD", "Z_LOC", "GR", "RHOB", "NPHI", "RDEP", "DTC"]).dropna()
    d = d[d.RDEP > 0].sort_values(["WELL", "DEPTH_MD"], kind="stable")
    d = d[d.groupby("WELL").cumcount() % 5 == 0]
    d = d[d.groupby("WELL").WELL.transform("size") >= 100].reset_index(drop=True)
    d["TVD"], d["LOG_RDEP"] = -d.Z_LOC, np.log10(d.RDEP)
    wells = np.random.default_rng(SEED).permutation(np.sort(d.WELL.unique()))
    fold = d.WELL.map({w: i % 10 for i, w in enumerate(wells)})
    print(len(d), "samples,", len(wells), "wells", flush=True)
    error = pd.DataFrame(index=d.index)
    for name in methods():
        p = np.empty(len(d))
        for k in range(10):
            columns, model = methods()[name]
            a, b = fold != k, fold == k
            p[b] = model.fit(d.loc[a, columns], d.loc[a, "DTC"]).predict(d.loc[b, columns])
        error[name] = np.abs(p - d.DTC)
        print(name, round(error[name].mean(), 3), flush=True)
    g = error.groupby(d.WELL)
    out = g.mean().add_prefix("mae_")
    out = out.join(error.pow(2).groupby(d.WELL).mean().add_prefix("mse_"))
    out.insert(0, "n", g.size())
    out.rename_axis("region").reset_index().to_csv(target, index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
