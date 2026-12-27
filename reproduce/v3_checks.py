"""Checks added in version 0.3.0: joint test, yearly calibration, record caps and fold effect.

usage: python reproduce/v3_checks.py reproduce/data OUTPUT_FOLDER

reproduce.py runs these checks and compares them with reproduce/expected.
"""
import itertools
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

import geoweightcheck as gw

DRAWS, SEED = 20000, 42
AIR = ["idw", "kriging", "ridge", "rf", "xgb", "lgbm", "lgbm_idw"]


def gains(errors):
    return [errors[:, b] - errors[:, a] for a, b in itertools.combinations(range(errors.shape[1]), 2)]


def pair_table(n, errors, order=None):
    rows = []
    for d in gains(errors):
        equal, ratio = d.mean(), abs(d.mean()) / gw.chance_sd(d, n)
        r = dict(lead_ratio=ratio, changes=np.sign(equal) != np.sign(d @ n), formula=NormalDist().cdf(-ratio),
                 correlation=np.corrcoef(n, d)[0, 1], critical_correlation=ratio / np.sqrt(len(n) - 1))
        if order is not None:
            r["permutation"] = np.mean(np.sign(n[order] @ d) != np.sign(equal))
        rows.append(r)
    return pd.DataFrame(rows)


def yearly(data):
    rng, out = np.random.default_rng(SEED), []
    for (pollutant, year), x in data.groupby(["pollutant", "year"]):
        n = x.n.to_numpy(float)
        order = np.argsort(rng.random((DRAWS, len(n))), axis=1)
        out.append(pair_table(n, x[AIR].to_numpy(), order).assign(pollutant=pollutant, year=year))
    return pd.concat(out)


def yearly_above(data, ratio=2):
    """Changes among pairs above a ratio, when a province keeps its assignment in all years of a pollutant."""
    rng, null, seen, pairs = np.random.default_rng(SEED), np.zeros(DRAWS), 0, 0
    for _, z in data.groupby("pollutant"):
        names = np.sort(z.region.unique())
        key = rng.random((DRAWS, len(names)))
        for _, x in z.groupby("year"):
            x = x.sort_values("region")
            n = x.n.to_numpy(float)
            w = n[np.argsort(key[:, np.searchsorted(names, x.region)], axis=1)]
            for d in gains(x[AIR].to_numpy()):
                if abs(d.mean()) / gw.chance_sd(d, n) > ratio:
                    null += np.sign(w @ d) != np.sign(d.mean())
                    seen += int(np.sign(d @ n) != np.sign(d.mean()))
                    pairs += 1
    return dict(pairs=pairs, changed=seen, expected=null.mean(), p=(1 + (null >= seen).sum()) / (DRAWS + 1))


def caps(sets):
    rows = []
    for q in (None, .9, .75, .5, .25):
        part, kept, total, cv = [], 0, 0, []
        for n, errors in sets:
            w = n if q is None else np.minimum(n, np.quantile(n, q))
            kept, total = kept + w.sum(), total + n.sum()
            cv.append(w.std() / w.mean())
            part.append(pair_table(w, errors))
        t = pd.concat(part)
        rows.append(dict(cap_quantile=q or 1, records_kept=kept / total, cv_min=min(cv), cv_max=max(cv), pairs=len(t),
                         above_2=int((t.lead_ratio > 2).sum()), changes=int(t.changes.sum()), formula=t.formula.sum()))
    return pd.DataFrame(rows)


def fold_effect(d, fold, draws=2000, seed=SEED):
    """Intraclass correlation of gains within folds, its permutation p value and the variance inflation of the mean."""
    f = pd.factorize(fold)[0]
    m, size, e = np.bincount(f), len(d), d - d.mean()
    k = len(m)
    between = lambda x: (np.bincount(f, weights=x, minlength=k) ** 2 / m).sum()
    b = between(e)
    msb, msw, n0 = b / (k - 1), (e @ e - b) / (size - k), (size - (m ** 2).sum() / size) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    rng = np.random.default_rng(seed)
    null = np.array([between(rng.permutation(e)) for _ in range(draws)])
    return icc, (1 + (null >= b * (1 - 1e-12)).sum()) / (draws + 1), 1 + ((m ** 2).sum() / size - 1) * icc


def main(data, out):
    data, out = Path(data), Path(out)
    full = pd.read_csv(data / "region_scores_full.csv")
    columns = ["mae_" + m for m in AIR]
    sets = [(x.n.to_numpy(float), x[columns].to_numpy()) for _, x in full.groupby("pollutant")]
    joint = []
    for label, drop in {"all provinces": (), "without Istanbul": ("İstanbul",), "without Ankara": ("Ankara",),
                        "without Istanbul and Ankara": ("İstanbul", "Ankara")}.items():
        part = full[~full.region.isin(drop)].sort_values("pollutant", kind="stable")
        r = gw.joint_shift_test(part, columns, by="pollutant", draws=DRAWS, seed=SEED)
        joint.append(dict(set=label, pairs=r["pairs"], significant=r["significant"], expected=r["expected"], p=r["p"],
                          **{f"p_{g['pollutant']}": g["p"] for g in r["groups"]}))
    pd.DataFrame(joint).to_csv(out / "joint_test.csv", index=False)
    y = pd.read_csv(data / "region_mae_by_year.csv")
    y = y[y.year <= 2025]
    pd.DataFrame([dict(set=k, **yearly_above(v)) for k, v in {"all provinces": y, "without Istanbul": y[y.region != "İstanbul"]}.items()]
                 ).to_csv(out / "yearly_above_2.csv", index=False)
    rows = []
    for label, part in {"all provinces": y, "without Istanbul": y[y.region != "İstanbul"]}.items():
        t = yearly(part)
        g = t.groupby(pd.cut(t.lead_ratio, [0, .5, 1, 1.5, 2, np.inf]).astype(str))
        rows.append(g.agg(pairs=("changes", "size"), changed=("changes", "sum"), formula=("formula", "sum"),
                          permutation=("permutation", "sum")).reset_index().assign(set=label))
    pd.concat(rows).to_csv(out / "yearly_calibration.csv", index=False)
    caps(sets).to_csv(out / "record_caps_air.csv", index=False)
    folds = pd.read_csv(data / "province_folds.csv")
    icc = []
    for p, x in full.groupby("pollutant"):
        x = x.merge(folds[folds.pollutant == p], on=["pollutant", "region"])
        for (a, b), d in zip(itertools.combinations(AIR, 2), gains(x[columns].to_numpy())):
            icc.append((p, a, b, *fold_effect(d, x.fold)))
    pd.DataFrame(icc, columns=["pollutant", "model_a", "model_b", "icc", "p", "variance_inflation"]).to_csv(out / "fold_effect_air.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:3])
