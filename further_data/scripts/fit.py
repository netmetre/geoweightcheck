"""Errors of seven methods in withheld regions, one table of regional scores per benchmark.

usage: python fit.py TABLE_FOLDER SCORE_FOLDER [NAME ...]
NAME is a data set (soil, ice, respiration, ocean); all are run by default.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

SEED, FOLDS, SMALLEST = 42, 10, 10
SETS = {
    "soil": (["cec", "bulk_density", "water_1500kpa"], ["clay", "sand", "organic_carbon", "ph", "top", "bottom"], ["state", "county"]),
    "ice": (["thickness"], ["elevation", "relative_elevation", "center_distance", "log_area", "latitude"], ["glacier", "survey"]),
    "respiration": (["respiration"], ["latitude", "mat", "map", "year", "forest", "grassland", "agriculture", "wetland", "shrubland",
                                      "desert", "evergreen", "deciduous"], ["country", "study"]),
    "ocean": (["oxygen", "phosphate", "silicate", "nitrate"],
              ["temperature", "salinity", "log_depth", "abs_latitude", "season_sin", "season_cos"], ["square", "cruise"]),
}


def methods():
    forest = dict(n_estimators=200, min_samples_leaf=20, n_jobs=-1, random_state=SEED)
    return {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "quadratic": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), Ridge(1.0)),
        "knn": make_pipeline(StandardScaler(), KNeighborsRegressor(50, weights="distance", n_jobs=-1)),
        "rf": RandomForestRegressor(**forest),
        "extra_trees": ExtraTreesRegressor(**forest),
        "lgbm": LGBMRegressor(n_estimators=500, learning_rate=.05, num_leaves=31, min_child_samples=100, random_state=SEED, n_jobs=-1, verbose=-1),
        "xgb": XGBRegressor(n_estimators=500, learning_rate=.05, max_depth=6, random_state=SEED, n_jobs=-1),
    }


def scores(d, region, target, predictors, by=()):
    d = d[d[target].notna()]
    d = d[d.groupby(region)[region].transform("size") >= SMALLEST].reset_index(drop=True)
    units = np.random.default_rng(SEED).permutation(np.sort(d[region].astype(str).unique()))
    fold = d[region].astype(str).map(dict(zip(units, np.arange(len(units)) % FOLDS))).to_numpy()
    x, y = d[predictors].to_numpy(float), d[target].to_numpy(float)
    error = pd.DataFrame({m: np.zeros(len(d)) for m in methods()})
    for k in range(FOLDS):
        train, test = fold != k, fold == k
        for m, model in methods().items():
            error.loc[test, m] = model.fit(x[train], y[train]).predict(x[test]) - y[test]
    keys = [d[region].rename("region")] + [d[b] for b in by]
    wide = pd.concat([error.abs().add_prefix("mae_"), (error ** 2).add_prefix("mse_")], axis=1)
    out = wide.groupby(keys).mean()
    out.insert(0, "n", wide.groupby(keys).size())
    out = out.reset_index()
    out.insert(1, "fold", out.region.astype(str).map(dict(zip(units, np.arange(len(units)) % FOLDS))))
    return out


if __name__ == "__main__":
    source, target_folder = Path(sys.argv[1]), Path(sys.argv[2])
    target_folder.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[3:] or SETS:
        targets, predictors, units = SETS[name]
        d = pd.read_csv(source / f"{name}.csv.gz", low_memory=False)
        for region in units:
            for target in targets:
                start = time.time()
                file = target_folder / f"{name}__{target}__{region}.csv"
                if name == "ocean":
                    by = scores(d, region, target, predictors, ["year"])
                    by.round(6).to_csv(target_folder / f"{name}__{target}__{region}__by_year.csv", index=False)
                    cols = [c for c in by if c.startswith(("mae_", "mse_"))]
                    total = by[["region", "fold"]].join(by[cols].mul(by.n, axis=0)).assign(n=by.n).groupby(["region", "fold"], as_index=False).sum()
                    total[cols] = total[cols].div(total.n, axis=0)
                    s = total[["region", "fold", "n"] + cols]
                else:
                    s = scores(d, region, target, predictors)
                s.round(6).to_csv(file, index=False)
                print(file.name, len(s), f"{time.time() - start:.0f} s", flush=True)
