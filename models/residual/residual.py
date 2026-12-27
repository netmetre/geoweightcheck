"""Compare a predeclared shrinkage rule with direct and residual baselines."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seasonal"))
import seasonal as common

DEV, TEST, END = "2025-01-01", "2026-01-01", "2026-07-27"
ARM_NAMES = ("environment", "idw", "fusion", "residual_full", "residual_fixed")
SCORED = (*ARM_NAMES, "fixed_dev", "residual_adaptive")
FIXED = (0., .25, .5, .75, 1.)
ADAPTIVE = tuple(
    rule for rule in itertools.product(FIXED[1:], (None, 25., 75.), (0., 2.), (None, .30, .60))
    if rule[1:] != (None, 0., None)
)


def correction(neighbors, train, test, anchor_rows, anchor_residuals):
    residual = np.full_like(neighbors.values, np.nan)
    residual[neighbors.day[anchor_rows], neighbors.station[anchor_rows]] = anchor_residuals
    allowed = np.zeros(len(neighbors.dist), bool)
    allowed[np.unique(neighbors.station[train])] = True
    d = np.where(allowed[None, :], neighbors.dist, np.inf)
    nearest = np.argsort(d, axis=1, kind="stable")[:, :10]
    target = neighbors.station[test]
    source = nearest[target]
    r = residual[neighbors.day[test, None], source]
    distance = d[target[:, None], source]
    valid = np.isfinite(r) & np.isfinite(distance)
    weights = np.where(valid, 1 / np.maximum(distance, .5)**2, 0.)
    usable = weights.sum(axis=1)
    clean = np.where(valid, r, 0.)
    mean = np.divide((weights * clean).sum(axis=1), usable, out=np.zeros(len(test)), where=usable > 0)
    var = np.divide((weights * (clean - mean[:, None])**2).sum(axis=1),
                    usable, out=np.zeros(len(test)), where=usable > 0)
    square = (weights**2).sum(axis=1)
    effective = np.divide(usable**2, square, out=np.zeros(len(test)), where=square > 0)
    closest = np.min(np.where(valid, distance, np.inf), axis=1)
    return mean, np.sqrt(var), effective, closest, usable > 0


def predictions(panel, x, y, neighbor, train, test, threads):
    train_groups = panel.iloc[train].group_id.unique()
    assert not set(train_groups) & set(panel.iloc[test].group_id)
    assert panel.iloc[test].tarih.min() > panel.iloc[train].tarih.max()
    is_anchor = panel.group_id.isin(train_groups)
    is_timely = panel.tarih.between(panel.iloc[test].tarih.min(), panel.iloc[test].tarih.max())
    source = np.flatnonzero((is_anchor & is_timely).to_numpy())
    assert not np.intersect1d(source, test).size
    idw_train, _, _ = neighbor.features(train, train)
    idw_test, _, _ = neighbor.features(train, test)
    z = np.log1p(y[train])
    p = dict(objective="regression", learning_rate=.05, num_leaves=31, min_data_in_leaf=1000,
             bagging_fraction=.8, bagging_freq=1, feature_fraction=.5, lambda_l2=10,
             seed=42, num_threads=threads, force_col_wise=True, deterministic=True, verbosity=-1)
    env = lgb.train(p, lgb.Dataset(x[train], label=z), num_boost_round=500)

    def env_log(rows):
        return np.clip(env.predict(x[rows], num_threads=threads), z.min(), z.max())

    target_base = env_log(test)
    anchor_error = np.log1p(y[source]) - env_log(source)
    local, spread, neff, closest, observed_sources = correction(neighbor, train, test, source, anchor_error)
    assert np.array_equal(observed_sources, np.isfinite(idw_test))
    in_train = np.column_stack((x[train], idw_train.astype("float32")))
    in_test = np.column_stack((x[test], idw_test.astype("float32")))
    fusion = lgb.train(p, lgb.Dataset(in_train, label=z), num_boost_round=500)
    fused_log = np.clip(fusion.predict(in_test, num_threads=threads), z.min(), z.max())
    return panel.iloc[test][["istasyon_id", "il", "tarih"]].assign(
        y=y[test], base=target_base, upper=z.max(), delta=local, spread=spread, neff=neff, closest=closest,
        environment=np.expm1(target_base), idw=np.expm1(idw_test), fusion=np.expm1(fused_log),
    )


def residual_prediction(run, rule):
    magnitude, distance_scale, k, variability_scale = rule
    weight = np.full(len(run), magnitude)
    if distance_scale is not None:
        weight *= np.exp(-run.closest.to_numpy() / distance_scale)
    if k:
        count = run.neff.to_numpy()
        weight *= count / (count + k)
    if variability_scale is not None:
        weight /= 1 + (run.spread.to_numpy() / variability_scale)**2
    return np.expm1(np.clip(run.base.to_numpy() + weight * run.delta.to_numpy(), 0., run.upper.to_numpy()))


def fit(dev):
    _, inverse, counts = np.unique(dev.il, return_inverse=True, return_counts=True)
    record_weights = 1. / (counts[inverse] * len(counts))
    y = dev.y.to_numpy()

    def error(values):
        return float(np.dot(np.abs(values - y), record_weights))

    fixed_candidates = [(a, None, 0., None) for a in FIXED]
    fixed = min(fixed_candidates, key=lambda rule: error(residual_prediction(dev, rule)))
    adaptive = min(ADAPTIVE, key=lambda rule: error(residual_prediction(dev, rule)))
    dev["residual_full"] = residual_prediction(dev, (1., None, 0., None))
    dev["residual_fixed"] = residual_prediction(dev, fixed)
    best_arm = min(ARM_NAMES, key=lambda name: error(dev[name].to_numpy()))
    return fixed, adaptive, best_arm


def score(data, thresholds, high_threshold):
    for name in SCORED:
        data[f"alert_{name}"] = data[name].gt(thresholds[name])
    data["high"] = data.y.ge(high_threshold)
    return data


def summary(data, output, pollutant):
    rng = np.random.default_rng(42)
    profiles, comparisons = [], []
    for period, frame in [("all", data), *data.groupby("period", sort=True)]:
        abs_err = frame[list(SCORED)].sub(frame.y, axis=0).abs()
        by_province = abs_err.groupby(frame.il).mean()
        index = rng.integers(len(by_province), size=(20000, len(by_province)))
        for arm in SCORED:
            h = frame.high
            a = frame[f"alert_{arm}"]
            profiles.append([pollutant, period, arm, len(frame), len(by_province), by_province[arm].mean(),
                             abs_err[arm].mean(), int(h.sum()), int((h & a).sum()), int((~h & a).sum()),
                             (h & a).sum()/h.sum(), (~h & a).sum()/(~h).sum()])
            gain = (by_province[arm] - by_province.residual_adaptive).to_numpy()
            lo, hi = np.quantile(gain[index].mean(axis=1), [.025, .975])
            comparisons.append([pollutant, period, arm, len(by_province), gain.mean(), lo, hi])
    cols = "pollutant period method n provinces province_mae pooled_mae high tp fp recall fpr"
    pd.DataFrame(profiles, columns=cols.split()).to_csv(output/f"{pollutant}_metrics.csv", index=False)
    pd.DataFrame(comparisons, columns="pollutant period comparator provinces gain lower upper".split()
                 ).to_csv(output/f"{pollutant}_effects.csv", index=False)


def evaluate(panel, features, pollutant, output, threads):
    p = panel.loc[panel[pollutant].notna()].reset_index(drop=True)
    x, y = p[features].to_numpy("float32"), p[pollutant].to_numpy(float)
    assert y.min() >= 0
    neighbor = common.Neighbors(p, y)
    early = p.tarih.lt(DEV).to_numpy()
    before_test = p.tarih.lt(TEST).to_numpy()
    group = p.group_id.to_numpy()
    notes, frames = [], []
    for outer in range(3):
        blocks = []
        for inner in [i for i in range(3) if i != outer]:
            train = np.flatnonzero(early & (group != outer) & (group != inner))
            hold = np.flatnonzero(~early & before_test & (group == inner))
            print(f"{pollutant} outer={outer} inner={inner}: {len(train):,}/{len(hold):,}", flush=True)
            blocks.append(predictions(p, x, y, neighbor, train, hold, threads))
        dev = pd.concat(blocks, ignore_index=True).dropna(subset=["idw"]).copy()
        fixed, adaptive, baseline = fit(dev)
        dev["fixed_dev"] = dev[baseline]
        dev["residual_adaptive"] = residual_prediction(dev, adaptive)
        train = np.flatnonzero(before_test & (group != outer))
        test = np.flatnonzero(~before_test & (group == outer))
        threshold = float(np.quantile(y[train], .90))
        neg = dev.loc[dev.y.lt(threshold)]
        cuts = {arm: float(np.quantile(neg[arm], .95, method="higher")) for arm in SCORED}
        print(f"{pollutant} outer={outer}: {len(train):,}/{len(test):,}, rules frozen: {fixed}, {adaptive}, {baseline}", flush=True)
        e = predictions(p, x, y, neighbor, train, test, threads).dropna(subset=["idw"]).copy()
        assert set(e.il).isdisjoint(dev.il)
        e["residual_full"] = residual_prediction(e, (1., None, 0., None))
        e["residual_fixed"] = residual_prediction(e, fixed)
        e["fixed_dev"] = e[baseline]
        e["residual_adaptive"] = residual_prediction(e, adaptive)
        e["outer"] = outer
        e["period"] = pd.cut(e.tarih, pd.to_datetime([TEST, "2026-04-01", "2026-07-01", END]),
                             labels=["Q1", "Q2", "July"], right=False)
        frames.append(score(e, cuts, threshold))
        notes.append(dict(outer=outer, train=len(train), target=len(test), scored=len(e),
                          fixed=fixed, adaptive=adaptive, baseline=baseline, high=threshold, cuts=cuts))
    combined = pd.concat(frames, ignore_index=True)
    assert not combined.duplicated(["istasyon_id", "tarih"]).any()
    summary(combined, output, pollutant)
    combined.to_parquet(output/f"{pollutant}_matched.parquet", index=False)
    (output/f"{pollutant}_settings.json").write_text(json.dumps(notes, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("project", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--pollutants", nargs="+", choices=common.POLLUTANTS, default=common.POLLUTANTS)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    common.END = END
    panel, features, groups, data_path, feature_path = common.load_panel(a.project)
    panel = panel.rename(columns={"group": "group_id"})
    assert len(features) == 108, len(features)
    signature = dict(code_sha256=common.sha(Path(__file__)), seasonal_sha256=common.sha(Path(common.__file__)),
                     panel_sha256=common.sha(data_path), feature_spec_sha256=common.sha(feature_path),
                     province_groups=groups, predictor_count=len(features),
                     lightgbm=lgb.__version__, development=DEV, heldout=TEST, end_exclusive=END)
    (a.output/"signature.json").write_text(json.dumps(signature, indent=2, ensure_ascii=False), encoding="utf8")
    for pollutant in a.pollutants:
        evaluate(panel, features, pollutant, a.output, a.threads)


if __name__ == "__main__":
    main()

