"""Blocked retrospective evaluation; selection uses only inner development data."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from pyproj import Transformer

POLLUTANTS = ("PM10", "NO2", "SO2", "O3")
ARMS = ("environment", "idw", "fusion")
EVALUATED = (*ARMS, "best_fixed_dev", "selector")
START, DEV, TEST, END = "2022-01-01", "2024-01-01", "2024-12-01", "2025-12-01"
CUTS = [TEST, "2025-03-01", "2025-06-01", "2025-09-01", END]
SEASONS = ["winter", "spring", "summer", "autumn"]
SAT = ["s5p_no2_mol_m2", "s5p_so2_mol_m2", "modis_aod550"]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_panel(project):
    path = project / "islenmis/v10_duyarlilik/history_v10B_no2cols.parquet"
    feature_path = project / "temporal_holdout_v9/ozellikler.json"
    features = [x for x in json.loads(feature_path.read_text(encoding="utf-8-sig"))
                if not x.startswith("tuik_") and x != "yil"]
    assert not set(features) & set((*POLLUTANTS, "istasyon_id", "tarih", "il"))
    derived = {"doy_sin", "doy_cos", *(x + "_eksik" for x in SAT)}
    cols = list(dict.fromkeys(["istasyon_id", "il", "tarih", *POLLUTANTS,
                               *(x for x in features if x not in derived)]))
    panel = pd.read_parquet(path, columns=cols)
    panel["tarih"] = pd.to_datetime(panel["tarih"])
    panel = panel.loc[panel["tarih"].ge(START) & panel["tarih"].lt(END)].copy()
    assert not panel.duplicated(["istasyon_id", "tarih"]).any()
    assert panel.groupby("istasyon_id")["il"].nunique().eq(1).all()
    panel.loc[panel["modis_aod550"].ge(3), "modis_aod550"] = np.nan
    for col in [x for x in features if x.startswith("yapilasma_oran_")]:
        panel[col] = panel[col].clip(upper=1)
    angle = 2 * np.pi * panel["yilin_gunu"] / 365.25
    panel["doy_sin"], panel["doy_cos"] = np.sin(angle), np.cos(angle)
    for col in SAT:
        panel[col + "_eksik"] = panel[col].isna().astype("int8")
    order = np.random.default_rng(42).permutation(sorted(panel["il"].unique()))
    groups = {str(name): i % 3 for i, name in enumerate(order)}
    panel["group"] = panel["il"].map(groups)
    return panel, features, groups, path, feature_path


class Neighbors:
    def __init__(self, panel, observed):
        station = panel.groupby("istasyon_id", sort=True)[["lon", "lat"]].first()
        assert station.notna().all().all()
        project = Transformer.from_crs("EPSG:4326",
            "+proj=laea +lat_0=39 +lon_0=35 +datum=WGS84 +units=m", always_xy=True)
        x, y = project.transform(station["lon"].to_numpy(), station["lat"].to_numpy())
        self.dist = np.hypot(x[:, None] - x, y[:, None] - y) / 1000
        np.fill_diagonal(self.dist, np.inf)
        self.station = station.index.get_indexer(panel["istasyon_id"])
        _, self.day = np.unique(panel["tarih"].to_numpy(), return_inverse=True)
        self.values = np.full((self.day.max() + 1, len(station)), np.nan)
        self.values[self.day, self.station] = np.log1p(observed)

    def features(self, train, rows):
        allowed = np.zeros(len(self.dist), bool)
        allowed[np.unique(self.station[train])] = True
        assert allowed.sum() >= 10
        eligible = np.where(allowed[None, :], self.dist, np.inf)
        nearest = np.argsort(eligible, axis=1, kind="stable")[:, :10]
        station = self.station[rows]
        chosen = nearest[station]
        values = self.values[self.day[rows, None], chosen]
        distance = eligible[station[:, None], chosen]
        valid = np.isfinite(values) & np.isfinite(distance)
        weights = np.where(valid, 1 / np.maximum(distance, .5)**2, 0)
        denom = weights.sum(axis=1)
        avg = np.full(len(rows), np.nan)
        np.divide((weights * np.where(valid, values, 0)).sum(axis=1), denom, out=avg, where=denom > 0)
        return avg, valid.sum(axis=1), np.min(np.where(valid, distance, np.inf), axis=1)


def forecast(panel, x, y, neighbors, train, test, threads):
    assert len(train) and len(test)
    assert not set(panel.iloc[train]["il"]) & set(panel.iloc[test]["il"])
    assert panel.iloc[train]["tarih"].max() < panel.iloc[test]["tarih"].min()
    train_idw, _, _ = neighbors.features(train, train)
    test_idw, count, distance = neighbors.features(train, test)
    target = np.log1p(y[train])
    params = dict(objective="regression", learning_rate=.05, num_leaves=31, min_data_in_leaf=1000,
                  bagging_fraction=.8, bagging_freq=1, feature_fraction=.5, lambda_l2=10,
                  seed=42, num_threads=threads, force_col_wise=True, deterministic=True, verbosity=-1)
    pred = {"idw": np.expm1(test_idw)}
    for arm in ("environment", "fusion"):
        xr, xt = x[train], x[test]
        if arm == "fusion":
            xr = np.column_stack((xr, train_idw.astype("float32")))
            xt = np.column_stack((xt, test_idw.astype("float32")))
        model = lgb.train(params, lgb.Dataset(xr, label=target), num_boost_round=500)
        pred[arm] = np.expm1(np.clip(model.predict(xt, num_threads=threads), target.min(), target.max()))
    return panel.iloc[test][["istasyon_id", "il", "tarih"]].assign(
        observed=y[test], count=count, distance=distance, **pred)


def loss(data, arms):
    return data[list(arms)].sub(data["observed"], axis=0).abs()


def matched(frame):
    data = frame.loc[frame[list(ARMS)].notna().all(axis=1)].copy()
    return data.assign(context=np.where(data["count"].ge(5), 2, 0) + data["distance"].gt(25).astype(int))


def choose(dev):
    def best(sample):
        return loss(sample, ARMS).groupby(sample["il"]).mean().mean().idxmin()
    fixed = best(dev)
    rule = {int(k): best(g) if len(g) >= 200 and g["il"].nunique() >= 5 else fixed
            for k, g in dev.groupby("context")}
    return fixed, rule


def apply(frame, fixed, rule):
    picks = frame["context"].map(rule).fillna(fixed)
    values = np.select([picks.eq(a) for a in ARMS], [frame[a] for a in ARMS], np.nan)
    assert np.isfinite(values).all()
    return frame.assign(chosen_arm=picks, best_fixed_dev=frame[fixed], selector=values)


def summarize(result, pollutant, output):
    rng = np.random.default_rng(20261127)
    metrics, effects = [], []
    for season, frame in [("all", result), *result.groupby("season", observed=True)]:
        errors = loss(frame, EVALUATED)
        province = errors.groupby(frame["il"]).mean()
        for name in EVALUATED:
            alert = frame[f"alert_{name}"]
            high = frame["high"]
            tp, fp = int((alert & high).sum()), int((alert & ~high).sum())
            metrics.append([pollutant, season, name, len(frame), len(province), province[name].mean(),
                            errors[name].mean(), int(high.sum()), tp, fp, tp / high.sum(), fp / (~high).sum()])
        draws = rng.integers(len(province), size=(20000, len(province)))
        for comparator in ("best_fixed_dev", *ARMS):
            gain = (province[comparator] - province["selector"]).to_numpy()
            lo, hi = np.quantile(gain[draws].mean(axis=1), [.025, .975])
            effects.append([pollutant, season, comparator, len(gain), gain.mean(), lo, hi])
    names = "pollutant season method n provinces province_mae pooled_mae high true_alerts false_alerts recall false_positive_rate"
    pd.DataFrame(metrics, columns=names.split()).to_csv(output / f"{pollutant}_metrics.csv", index=False)
    pd.DataFrame(effects, columns="pollutant season comparator provinces mean_gain lower upper".split()
                 ).to_csv(output / f"{pollutant}_effects.csv", index=False)


def run(panel, features, pollutant, output, threads):
    panel = panel.loc[panel[pollutant].notna()].reset_index(drop=True)
    y = panel[pollutant].to_numpy(float)
    x = panel[features].to_numpy(dtype="float32")
    assert y.min() >= 0
    neighbors = Neighbors(panel, y)
    early = panel["tarih"].lt(DEV).to_numpy()
    pretest = panel["tarih"].lt(TEST).to_numpy()
    groups = panel["group"].to_numpy()
    notes, pieces = [], []
    for outer in range(3):
        start = time.monotonic()
        parts = []
        for inner in [g for g in range(3) if g != outer]:
            keep = np.flatnonzero(early & (groups != inner) & (groups != outer))
            hold = np.flatnonzero(pretest & ~early & (groups == inner))
            print(f"{pollutant} outer {outer} inner {inner}: {len(keep):,} training / {len(hold):,} development", flush=True)
            parts.append(forecast(panel, x, y, neighbors, keep, hold, threads))
        raw_dev = pd.concat(parts, ignore_index=True)
        train = np.flatnonzero(pretest & (groups != outer))
        test = np.flatnonzero(~pretest & (groups == outer))
        print(f"{pollutant} outer {outer}: {len(train):,} training / {len(test):,} evaluation", flush=True)
        raw_eval = forecast(panel, x, y, neighbors, train, test, threads)
        d, e = matched(raw_dev), matched(raw_eval)
        assert set(e["il"]).isdisjoint(d["il"])
        fixed, rules = choose(d)
        d, e = apply(d, fixed, rules), apply(e, fixed, rules)
        high = float(np.quantile(y[train], .90))
        negative = d.loc[d["observed"].lt(high)]
        thresholds = {name: float(np.quantile(negative[name], .95, method="higher")) for name in EVALUATED}
        e["high"] = e["observed"].ge(high)
        for name, threshold in thresholds.items():
            e[f"alert_{name}"] = e[name].gt(threshold)
        e["season"] = pd.cut(e["tarih"], pd.to_datetime(CUTS), labels=SEASONS, right=False)
        assert e["season"].notna().all()
        e["outer_group"] = outer
        notes.append(dict(outer=outer, test_targets=len(raw_eval), scored_targets=len(e),
                          development_targets=len(raw_dev), development_scored=len(d), fixed=fixed, rule=rules,
                          contexts={int(k): [len(g), int(g["il"].nunique())] for k, g in d.groupby("context")},
                          high_concentration=high, score_cutoffs=thresholds))
        pieces.append(e)
        print(f"{pollutant} fold {outer} done in {time.monotonic()-start:.1f}s; rule {rules}", flush=True)
    result = pd.concat(pieces, ignore_index=True)
    assert not result.duplicated(["istasyon_id", "tarih"]).any()
    result["pollutant"] = pollutant
    summarize(result, pollutant, output)
    result.to_parquet(output / f"{pollutant}_matched.parquet", index=False)
    (output / f"{pollutant}_policy.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--pollutants", nargs="+", choices=POLLUTANTS, default=POLLUTANTS)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, features, groups, feature_data, feature_spec = load_panel(args.project)
    signature = dict(panel_sha256=sha(feature_data), feature_sha256=sha(feature_spec),
                     source_sha256=sha(Path(__file__)), features=features, province_groups=groups,
                     seasons=CUTS, rounds=500, lightgbm=lgb.__version__)
    signature_path = args.out / "protocol_signature.json"
    if signature_path.exists():
        assert json.loads(signature_path.read_text(encoding="utf-8")) == signature, "Use a fresh directory for changed protocol"
    else:
        signature_path.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    for pollutant in args.pollutants:
        if not (args.out / f"{pollutant}_policy.json").exists():
            run(panel, features, pollutant, args.out, args.threads)


if __name__ == "__main__":
    main()

