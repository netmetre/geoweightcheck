"""False reassurance and detection of simple rules that call the order of two models safe.

usage: python simulate_rules.py OUT_FOLDER   (about two minutes)
Settings and outcomes are fixed in PROTOCOL.md, section "Simulation of decision rules".
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DRAWS, BLOCK, OUT = 20000, 4000, Path(sys.argv[1])
RULES = ["lambda>2", "lambda_s>2", "t>1.96", "t>3", "lead>2.5%", "lead>5%", "leave-largest-out"]


def block(rng, regions, cv, rho, power, tails, size):
    z = rng.standard_normal((size, regions))
    n = np.exp(np.sqrt(np.log1p(cv ** 2)) * z)
    e = rng.standard_normal((size, regions)) if tails == "normal" else rng.standard_t(4, (size, regions)) / np.sqrt(2)
    d = rho * z + np.sqrt(1 - rho ** 2) * e
    d *= n ** power
    # unit spread on average, known mean: the relation with the count is centered by its expectation
    spread = np.exp(power ** 2 * np.log1p(cv ** 2))
    if power:
        s2 = np.log1p(cv ** 2)
        d -= rho * power * np.sqrt(s2) * np.exp(power ** 2 * s2 / 2)
    d /= spread
    mu = 3 * rng.standard_normal(size) / np.sqrt(regions)
    d += mu[:, None]
    level = np.exp(rng.uniform(np.log(.03), np.log(.5), size))
    w = n / n.sum(1, keepdims=True)
    g, pooled = d.mean(1), (w * d).sum(1)
    c, dev = w - 1 / regions, d - g[:, None]
    sd = dev.std(1, ddof=1)
    t = np.abs(g) / (sd / np.sqrt(regions))
    lam = np.abs(g) / (sd * np.sqrt((c ** 2).sum(1)))
    lam_s = np.abs(g) / np.sqrt((c ** 2 * dev ** 2).sum(1))
    lead = np.abs(g) / sd * level
    k, i = n.argmax(1), np.arange(size)
    g2 = (d.sum(1) - d[i, k]) / (regions - 1)
    p2 = ((n * d).sum(1) - n[i, k] * d[i, k]) / (n.sum(1) - n[i, k])
    same = (np.sign(g) == np.sign(pooled)) & (np.sign(g2) == np.sign(g)) & (np.sign(p2) == np.sign(g))
    safe = np.stack([lam > 2, lam_s > 2, t > 1.96, t > 3, lead > .025, lead > .05, same])
    return safe, g * pooled < 0, g * mu < 0


rows = []
for regions, cv, rho, power, tails in itertools.product((15, 50, 100, 250), (.5, 1, 2, 3), (0, .1, .2, .3), (-.5, 0, .5), ("normal", "t4")):
    rng = np.random.default_rng([42, regions, int(10 * cv), int(10 * rho), int(10 * power) + 5, tails == "t4"])
    parts = [block(rng, regions, cv, rho, power, tails, BLOCK) for _ in range(DRAWS // BLOCK)]
    safe, rev, wrong = np.concatenate([p[0] for p in parts], 1), np.concatenate([p[1] for p in parts]), np.concatenate([p[2] for p in parts])
    for r, s in zip(RULES, safe):
        rows.append(dict(regions=regions, cv=cv, rho=rho, spread_power=power, tails=tails, rule=r, pairs=DRAWS, reversed=int(rev.sum()),
                         safe=int(s.sum()), safe_reversed=int((s & rev).sum()), safe_wrong_leader=int((s & wrong).sum())))
x = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
x.to_csv(OUT / "simulation_rules_all.csv", index=False)


def summary(keys):
    g = x.groupby(keys + ["rule"], sort=False)[["pairs", "reversed", "safe", "safe_reversed", "safe_wrong_leader"]].sum()
    return pd.DataFrame(dict(reversed_all=100 * g.reversed / g.pairs, false_reassurance=100 * g.safe_reversed / g.safe,
                             detection=100 * (1 - g.safe_reversed / g.reversed), called_safe=100 * g.safe / g.pairs,
                             wrong_leader=100 * g.safe_wrong_leader / g.safe)).round(2).reset_index()


x["relation"] = np.where(x.rho == 0, "unrelated", "related")
summary(["relation", "spread_power"]).to_csv(OUT / "simulation_rules_summary.csv", index=False)
summary(["rho"]).to_csv(OUT / "simulation_rules_by_rho.csv", index=False)
summary(["relation", "spread_power", "cv", "regions"]).to_csv(OUT / "simulation_rules_by_design.csv", index=False)
print(pd.read_csv(OUT / "simulation_rules_summary.csv").to_string())
