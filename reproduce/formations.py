"""Sonic log errors by formation, by lithostratigraphic group and by well, for several fold divisions.

usage: python reproduce/formations.py ERROR_FOLDER OUTPUT_FOLDER

ERROR_FOLDER holds err_SEED.pkl from models/wells/formations_fit.py. The rules are in
models/protocols/Formations.md. reproduce.py repeats the analysis of the first division
from the stored scores by formation and by group.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import geoweightcheck as gw
from v3_checks import DRAWS, SEED, caps, fold_effect, gains, pair_table

MODELS = ["depth_trend", "linear", "quadratic", "knn", "rf", "extra_trees", "lgbm"]


def scores(e, column, samples=100, wells=1):
    e = e.dropna(subset=[column])
    g = e.groupby(column)
    t = pd.concat([g.size().rename("n"), g.WELL.nunique().rename("wells"), g[MODELS].mean().add_prefix("mae_"),
                   e[MODELS].astype(float).pow(2).groupby(e[column]).mean().add_prefix("mse_")], axis=1)
    return t[(t.n >= samples) & (t.wells >= wells)].rename_axis("region").reset_index()


def summary(t, kind="mae_"):
    n, x = t.n.to_numpy(float), t[[kind + m for m in MODELS]].to_numpy()
    order = np.argsort(np.random.default_rng(SEED).random((DRAWS, len(n))), axis=1)
    p = pair_table(n, x, order)
    p.insert(0, "model_b", [b for a, b in itertools.combinations(MODELS, 2)])
    p.insert(0, "model_a", [a for a, b in itertools.combinations(MODELS, 2)])
    p["gain"], p["gain_pooled"] = [d.mean() for d in gains(x)], [np.average(d, weights=n) for d in gains(x)]
    null = sum((np.sign(n[order] @ d) != np.sign(d.mean())).astype(int) for d in gains(x))
    j = gw.joint_shift_test(t, [kind + m for m in MODELS], draws=DRAWS, seed=SEED)
    if kind == "mse_":
        q, e = np.sqrt(np.average(x, axis=0, weights=n)), np.sqrt(x.mean(0))
        changes = sum(np.sign(q[b] - q[a]) != np.sign(e[b] - e[a]) for a, b in itertools.combinations(range(len(MODELS)), 2))
    else:
        q, e, changes = np.average(x, axis=0, weights=n), x.mean(0), int(p.changes.sum())
    s = dict(regions=len(n), records=int(n.sum()), cv=n.std() / n.mean(), effective=n.sum() ** 2 / (n @ n), changes=changes,
             expected=null.mean(), lo=np.quantile(null, .025), hi=np.quantile(null, .975), p_changes=(1 + (null >= changes).sum()) / (DRAWS + 1),
             formula=p.formula.sum(), above_2=int((p.lead_ratio > 2).sum()), changes_above_2=int((p.changes & (p.lead_ratio > 2)).sum()),
             significant=j["significant"], p_joint=j["p"], best_equal=MODELS[e.argmin()], best_pooled=MODELS[q.argmin()])
    return s, p, dict(zip(MODELS, zip(e, q)))


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    rows, icc = [], []
    for f in sorted(source.glob("err_*.pkl"), key=lambda f: int(f.stem[4:]) if f.stem != "err_42" else 0):
        e, seed = pd.read_pickle(f), int(f.stem[4:])
        sets = {"wells": scores(e, "WELL"), "formations": scores(e, "FORMATION", 100, 3), "formations, 100 samples": scores(e, "FORMATION"),
                "groups": scores(e, "GROUP")}
        for label, t in sets.items():
            for kind in ("mae_", "mse_"):
                s, p, _ = summary(t, kind)
                rows.append(dict(seed=seed, set=label, error=kind[:3], **s))
                if seed == 42 and kind == "mae_" and label == "formations":
                    t.to_csv(out / "formation_scores.csv", index=False)
                    p.to_csv(out / "formation_pairs.csv", index=False)
                if seed == 42 and kind == "mae_" and label == "groups":
                    t.to_csv(out / "group_scores.csv", index=False)
        w = sets["wells"].merge(e.groupby("WELL").fold.first().rename_axis("region").reset_index(), on="region")
        for (a, b), d in zip(itertools.combinations(MODELS, 2), gains(w[["mae_" + m for m in MODELS]].to_numpy())):
            icc.append((seed, a, b, *fold_effect(d, w.fold)))
        if seed == 42:
            pd.concat([caps([(t.n.to_numpy(float), t[["mae_" + m for m in MODELS]].to_numpy())]).assign(set=k) for k, t in sets.items()]).to_csv(out / "record_caps_wells.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "formation_summary.csv", index=False)
    pd.DataFrame(icc, columns=["seed", "model_a", "model_b", "icc", "p", "variance_inflation"]).to_csv(out / "fold_effect_wells.csv", index=False)
