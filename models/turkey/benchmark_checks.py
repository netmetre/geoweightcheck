"""Post hoc checks of the seven-method benchmark under province folds.

usage: python benchmark_checks.py OOF_DIR KRIGING_DIR STATIC_PARQUET ANNUAL_PARQUET OUT_DIR
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

M = {"idw": "IDW", "ridge": "Ridge", "rf": "RF", "xgb": "XGBoost", "lgbm": "LightGBM", "lgbm_idw": "LightGBM+IDW", "ok": "Kriging"}
C = list(M)
PAIRS = list(itertools.combinations(range(len(C)), 2))
POLLUTANTS = ["PM10", "NO2", "SO2", "O3"]


def load(oof, kriging, pollutant):
    base = None
    for m in C:
        x = pd.read_parquet((kriging if m == "ok" else oof) / f"{pollutant}_il_{m}.parquet")
        x = x.sort_values(["istasyon_id", "tarih"], kind="stable").reset_index(drop=True)
        if base is None:
            base = x[["istasyon_id", "il", "tarih", "kat", "gozlem"]].copy()
            base["gozlem"] = base.gozlem.astype(float)
        assert (base.istasyon_id.values == x.istasyon_id.values).all() and (base.tarih.values == x.tarih.values).all()
        base[m] = (x.tahmin - base.gozlem).abs()
    # reference: same-day mean of log concentration over the training stations
    z = np.log1p(base.gozlem)
    day = z.groupby(base.tarih).agg(["sum", "count"])
    cell = z.groupby([base.tarih, base.kat]).agg(["sum", "count"])
    key = pd.MultiIndex.from_arrays([base.tarih, base.kat])
    s = day["sum"].reindex(base.tarih).to_numpy() - cell["sum"].reindex(key).to_numpy()
    k = day["count"].reindex(base.tarih).to_numpy() - cell["count"].reindex(key).to_numpy()
    with np.errstate(all="ignore"):
        base["day_mean"] = np.abs(np.expm1(s / k) - base.gozlem)
    return base.dropna(subset=C)


def flips(first, second):
    return [(i, j) for i, j in PAIRS if np.sign(first[j] - first[i]) != np.sign(second[j] - second[i])]


def main():
    oof, kriging, static, annual, out = map(Path, sys.argv[1:6])
    st = pd.read_parquet(static)[["istasyon_id", "il"]]
    an = pd.read_parquet(annual)
    an = an[an.yil == 2025].merge(st, on="istasyon_id").groupby("il")[["tuik_nufus", "tuik_nufus_yogunlugu"]].first()
    rng = np.random.default_rng(42)
    draws = 20000
    null_flips, null_shift, obs_shift = np.zeros(draws), [], []
    summary, loo, reversal, means = [], [], [], []
    for p in POLLUTANTS:
        b = load(oof, kriging, p)
        g = b.groupby("il")
        E = g[C].mean()
        n = g.size().to_numpy(float)
        pop = an.tuik_nufus.reindex(E.index).to_numpy(float)
        area = pop / an.tuik_nufus_yogunlugu.reindex(E.index).to_numpy(float)
        assert np.isfinite(pop).all() and np.isfinite(area).all()
        obs = g.gozlem.mean().to_numpy()
        S = b.groupby(["il", "istasyon_id"])[C].mean()
        e = E.to_numpy()
        sq = b[C].pow(2).groupby(b.il).mean().to_numpy()
        w = lambda a, v: np.average(a, axis=0, weights=v)
        v = {"equal": e.mean(0), "pooled": w(e, n), "station": S.to_numpy().mean(0), "population": w(e, pop), "area": w(e, area),
             "rmse_equal": np.sqrt(sq.mean(0)), "rmse_pooled": np.sqrt(w(sq, n)),
             "relative_equal": (e / obs[:, None]).mean(0), "relative_pooled": w(e / obs[:, None], n)}
        for a, c in [("equal", "pooled"), ("equal", "station"), ("equal", "population"), ("equal", "area"), ("pooled", "station"), ("pooled", "population"),
                     ("pooled", "area"), ("rmse_equal", "rmse_pooled"), ("relative_equal", "relative_pooled")]:
            f = flips(v[a], v[c])
            lead = [200 * abs(v[c][j] - v[c][i]) / (v[c][j] + v[c][i]) for i, j in f]
            summary.append(dict(check=f"{a} vs {c}", pollutant=p, flips=len(f), max_lead_pct=max(lead, default=0), best_first=M[C[v[a].argmin()]], best_second=M[C[v[c].argmin()]]))
        for y, h in b.groupby(pd.to_datetime(b.tarih).dt.year):
            q = h.groupby("il")
            f = flips(q[C].mean().to_numpy().mean(0), h[C].mean().to_numpy())
            summary.append(dict(check=f"year {y}", pollutant=p, flips=len(f), best_first=M[C[q[C].mean().to_numpy().mean(0).argmin()]], best_second=M[C[h[C].mean().to_numpy().argmin()]],
                                pairs="; ".join(f"{M[C[i]]}|{M[C[j]]}" for i, j in f)))
        for r in range(len(E)):
            k = np.arange(len(E)) != r
            a, c = e[k].mean(0), w(e[k], n[k])
            loo.append(dict(pollutant=p, left_out=E.index[r], flips=len(flips(a, c)), best_equal=M[C[a.argmin()]], best_pooled=M[C[c.argmin()]]))
        # chance benchmark: permuted counts, common to all pairs of a pollutant
        perm = n[np.argsort(rng.random((draws, len(n))), axis=1)]
        P = perm @ e / n.sum()
        shift = np.empty((draws, len(PAIRS)))
        for t, (i, j) in enumerate(PAIRS):
            d0 = v["equal"][j] - v["equal"][i]
            lead = lambda x, z: 200 * (z - x) / (z + x)
            null_flips += np.sign(P[:, j] - P[:, i]) != np.sign(d0)
            shift[:, t] = np.abs(lead(P[:, i], P[:, j]) - lead(v["equal"][i], v["equal"][j]))
            obs_shift.append(abs(lead(v["pooled"][i], v["pooled"][j]) - lead(v["equal"][i], v["equal"][j])))
        null_shift.append(shift)
        # bootstrap frequency with which the two averages of one draw disagree
        idx = np.random.default_rng(42).integers(len(n), size=(draws, len(n)))
        be = e[idx].mean(1)
        bp = np.einsum("ij,ijk->ik", n[idx], e[idx]) / n[idx].sum(1)[:, None]
        for i, j in PAIRS:
            reversal.append(dict(pollutant=p, pair=f"{M[C[i]]}|{M[C[j]]}", disagree=float(np.mean(np.sign(be[:, j] - be[:, i]) != np.sign(bp[:, j] - bp[:, i])))))
        q = b.dropna(subset=["day_mean"])
        rm = q.groupby("il").day_mean.mean()
        means.append(dict(pollutant=p, records=len(q), day_mean_equal=rm.mean(), day_mean_pooled=q.day_mean.mean(), **{f"{m}_{k}": x for m, k, x in
                     [(m, "equal", q.groupby("il")[m].mean().mean()) for m in C] + [(m, "pooled", q[m].mean()) for m in C]}))
    observed = sum(r["flips"] for r in summary if r["check"] == "equal vs pooled")
    ns = np.median(np.concatenate(null_shift, axis=1), axis=1)
    chance = dict(observed_flips=observed, null_mean=null_flips.mean(), null_q025=np.quantile(null_flips, .025), null_q975=np.quantile(null_flips, .975),
                  p_at_least=(1 + (null_flips >= observed).sum()) / (draws + 1), observed_median_shift_pct=np.median(obs_shift),
                  null_median_shift_pct=ns.mean(), null_shift_q975=np.quantile(ns, .975), p_shift=(1 + (ns >= np.median(obs_shift)).sum()) / (draws + 1))
    out.mkdir(exist_ok=True)
    k = np.bincount(null_flips.astype(int))
    pd.DataFrame(dict(order_changes=np.arange(len(k)), share=k / draws)).to_csv(out / "chance_distribution.csv", index=False)
    for name, rows in dict(checks_summary=summary, leave_one_province_out=loo, order_disagreement=reversal, reference_day_mean=means, chance_benchmark=[chance]).items():
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
