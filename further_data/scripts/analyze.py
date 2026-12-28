"""Lead ratios, reversals and joint tests for the regional scores written by fit.py.

usage: python analyze.py SCORE_FOLDER OUT_FOLDER
Outcomes and limits are fixed in PROTOCOL.md.
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

DRAWS, SEED, SPLITS = 20000, 42, 200
METHODS = ["linear", "quadratic", "knn", "rf", "extra_trees", "lgbm", "xgb"]
PAIRS = list(itertools.combinations(range(7), 2))
PRIMARY = {"state", "glacier", "country", "square"}
LIMITS = {"lambda": 2, "lambda_s": 2, "t": 1.96}


def gains(x):
    return np.stack([x[:, b] - x[:, a] for a, b in PAIRS], 1)


def measures(d, n):
    """Per pair: lead measures and whether the two averages disagree. d is regions x pairs."""
    r = len(n)
    c, g = n / n.sum() - 1 / r, d.mean(0)
    e = d - g
    sd = e.std(0, ddof=1)
    den = np.sqrt(c ** 2 @ e ** 2)
    return dict(gain_equal=g, gain_pooled=n @ d / n.sum(), t=abs(g) / (sd / r ** .5), **{"lambda": abs(g) / (sd * np.sqrt(c @ c)), "lambda_s": abs(g) / den},
                S=c @ e / den, reversed=g * (n @ d) < 0)


def assignments(n, draws=DRAWS):
    c = n / n.sum() - 1 / len(n)
    return np.vstack([c, c[np.argsort(np.random.default_rng(SEED).random((draws, len(n))), axis=1)]])


def null_stats(d, w, step=2000):
    """Shift and S of every pair for every assignment, in blocks to save memory."""
    e = d - d.mean(0)
    shift = np.vstack([w[i:i + step] @ e for i in range(0, len(w), step)])
    den = np.sqrt(np.vstack([w[i:i + step] ** 2 @ e ** 2 for i in range(0, len(w), step)]))
    return shift, np.abs(shift / den)


def joint(s):
    """Joint test with the threshold 0.05 and with the mean of S squared."""
    k = np.zeros(len(s))
    for v in s.T:
        p = (len(s) - np.searchsorted(np.sort(v), v * (1 - 1e-12))) / len(s)
        k += p <= .05
    m = (s ** 2).mean(1)
    return int(k[0]), float((k >= k[0]).mean()), float((m >= m[0] * (1 - 1e-12)).mean())


def auc(x, r):
    if not 0 < r.sum() < len(r):
        return np.nan
    s, v = x[~r][:, None], x[r][None]
    return float((s > v).mean() + .5 * (s == v).mean())


def split_half(d, n, lead, rng):
    out = []
    for _ in range(SPLITS):
        half = rng.permutation(len(n))
        a, b = half[:len(n) // 2], half[len(n) // 2:]
        m, other = measures(d[a], n[a]), measures(d[b], n[b])
        # reversal in the other half: its own two averages favor different models
        out.append([((m[k] > v).sum(), (other["reversed"] & (m[k] > v)).sum()) for k, v in LIMITS.items()] + [(len(PAIRS), other["reversed"].sum())])
    return np.array(out).sum(0)


def analyze(job):
    file, error, drop = job
    parts = Path(file).stem.split("__")
    s = pd.read_csv(file)
    name = dict(data=parts[0], target=parts[1], unit=parts[2], error=error, dropped="none", year="all")
    rows, tables = [], []
    groups = [("all", s)] if "year" not in s else list(s.groupby("year"))
    for year, part in groups:
        if year != "all":
            part = part[part.n >= 1]
        if drop:
            part = part.sort_values("n", kind="stable").iloc[:-1]
        x, n = part[[f"{error}_{m}" for m in METHODS]].to_numpy(), part.n.to_numpy(float)
        if len(n) < 15:
            continue
        d, m = gains(x), None
        m = measures(d, n)
        w = assignments(n, DRAWS if year == "all" else 5000)
        shift, stat = null_stats(d, w)
        rev = (shift[1:] + m["gain_equal"]) * m["gain_equal"] < 0
        k, p, p_free = joint(stat)
        lead = 200 * np.abs(m["gain_equal"]) / np.array([(x[:, a] + x[:, b]).mean() for a, b in PAIRS])
        equal, pooled = x.mean(0), n @ x / n.sum()
        num = rev.sum(1)
        r = name | dict(year=year, dropped="largest" if drop else "none", regions=len(n), records=int(n.sum()), cv=n.std() / n.mean(),
                        largest_share=n.max() / n.sum(), best_equal=METHODS[equal.argmin()], best_pooled=METHODS[pooled.argmin()],
                        reversed=int(m["reversed"].sum()), expected_formula=norm.sf(m["lambda"]).sum(), expected_random=num.mean(),
                        random_low=np.quantile(num, .025), random_high=np.quantile(num, .975), p_reversals=(1 + (num >= m["reversed"].sum()).sum()) / (len(num) + 1),
                        shifts_05=k, joint_p=p, joint_p_free=p_free)
        for key, v in LIMITS.items():
            up = m[key] > v
            r |= {f"above_{key}": int(up.sum()), f"above_{key}_reversed": int((up & m["reversed"]).sum()),
                  f"above_{key}_random": (rev[:, up].sum(1)).mean()}
        for key, v in (("lead", lead), ("t", m["t"]), ("lambda", m["lambda"]), ("lambda_s", m["lambda_s"])):
            r[f"auc_{key}"] = auc(v, m["reversed"])
        if year == "all" and not drop and error == "mae":
            h = split_half(d, n, lead, np.random.default_rng(SEED))
            for i, key in enumerate(list(LIMITS) + ["any"]):
                r[f"half_{key}"], r[f"half_{key}_reversed"] = h[i]
        rows.append(r)
        tables.append(pd.DataFrame({**{k: v for k, v in name.items() if k not in ("dropped", "year")}, "year": year, "dropped": r["dropped"], "joint_p": p,
                                    "model_a": [METHODS[a] for a, _ in PAIRS], "model_b": [METHODS[b] for _, b in PAIRS], "lead_percent": lead, **m,
                                    "share_random": rev.mean(0)}))
    return rows, tables


def total(x, keys):
    g = x.groupby(keys, sort=False)
    out = g[["reversed", "expected_formula", "expected_random"] + [c for c in x if c.startswith(("above_", "half_"))]].sum()
    out.insert(0, "pairs", g.size() * len(PAIRS))
    return out.reset_index()


if __name__ == "__main__":
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(map(str, folder.glob("*.csv")))
    jobs = [(f, e, k) for f in files for e in ("mae", "mse") for k in (False, True)]
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(analyze, jobs))
    x = pd.DataFrame([r for a, _ in res for r in a])
    q = pd.concat([t for _, b in res for t in b], ignore_index=True)
    x["level"] = np.where(x.year.astype(str) != "all", "single years", np.where(x.unit.isin(PRIMARY), "primary", "second"))
    q["level"] = np.where(q.year.astype(str) != "all", "single years", np.where(q.unit.isin(PRIMARY), "primary", "second"))
    x.round(5).to_csv(out / "benchmarks.csv", index=False)
    q.round(6).to_csv(out / "pairs.csv", index=False)
    t = total(x, ["level", "error", "dropped"])
    d = total(x, ["level", "error", "dropped", "data"])
    for table, keys in ((t, ["level", "error", "dropped"]), (d, ["level", "error", "dropped", "data"])):
        for k in ("lead_percent", "t", "lambda", "lambda_s"):
            table[f"auc_{k}"] = [auc(g[k].to_numpy(), g.reversed.to_numpy(bool)) for _, g in q.groupby(keys, sort=False)]
    t.round(4).to_csv(out / "totals.csv", index=False)
    d.round(4).to_csv(out / "totals_by_data.csv", index=False)
