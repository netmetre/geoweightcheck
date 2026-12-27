"""Errors of single samples for five divisions of the wells into folds (FORCE 2020 data).

usage: python models/wells/formations_fit.py train.csv OUTPUT_FOLDER

Writes err_SEED.pkl, the input of reproduce/formations.py. Seed 42 is the division of
well_logs.py. Data, predictors and models are those of well_logs.py.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import well_logs

SEEDS = (42, 1, 2, 3, 4)
NEEDED = ["WELL", "DEPTH_MD", "Z_LOC", "GR", "RHOB", "NPHI", "RDEP", "DTC"]


def main(source, target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(source, sep=";", usecols=[*NEEDED, "GROUP", "FORMATION"]).dropna(subset=NEEDED)
    d = d[d.RDEP > 0].sort_values(["WELL", "DEPTH_MD"], kind="stable")
    d = d[d.groupby("WELL").cumcount() % 5 == 0]
    d = d[d.groupby("WELL").WELL.transform("size") >= 100].reset_index(drop=True)
    d["TVD"], d["LOG_RDEP"] = -d.Z_LOC, np.log10(d.RDEP)
    for seed in SEEDS:
        wells = np.random.default_rng(seed).permutation(np.sort(d.WELL.unique()))
        fold = d.WELL.map({w: i % 10 for i, w in enumerate(wells)}).to_numpy()
        out = d[["WELL", "GROUP", "FORMATION"]].copy()
        out["fold"] = fold
        for name in well_logs.methods():
            start, p = time.time(), np.empty(len(d))
            for k in range(10):
                columns, model = well_logs.methods()[name]
                a, b = fold != k, fold == k
                p[b] = model.fit(d.loc[a, columns], d.loc[a, "DTC"]).predict(d.loc[b, columns])
            out[name] = np.abs(p - d.DTC).astype("float32")
            print(seed, name, round(out[name].mean(), 4), round(time.time() - start), "s", flush=True)
        out.to_pickle(target / f"err_{seed}.pkl")


if __name__ == "__main__":
    main(*sys.argv[1:3])
