"""Recompute the weighting results of the paper from the regional score files.

usage: python reproduce/reproduce.py [--output FOLDER] [--no-figures]

Writes one CSV per table, compares the values with reproduce/expected and
exits with an error if any of them differ.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

import formations
import further_data
import geoweightcheck as gw
import neighbor_similarity
import reference_range
import v3_checks
import yearly_reversed_pairs

HERE = Path(__file__).resolve().parent
DATA, EXPECTED = HERE / "data", HERE / "expected"
MODELS = {"idw": "IDW", "kriging": "Kriging", "ridge": "Ridge", "rf": "RF", "xgb": "XGBoost",
          "lgbm": "LightGBM", "lgbm_idw": "LightGBM+IDW"}
TEST = ["network", "pollutant", "period"]
DIVISIONS = {"New England": "09 23 25 33 44 50", "Middle Atlantic": "34 36 42",
             "East North Central": "17 18 26 39 55", "West North Central": "19 20 27 29 31 38 46",
             "South Atlantic": "10 11 12 13 24 37 45 51 54", "East South Central": "01 21 28 47",
             "West South Central": "05 22 40 48", "Mountain": "04 08 16 30 32 35 49 56", "Pacific": "06 41 53"}
CHECKS = []


def check(name, got, expected, tolerance=1e-9):
    """Record whether two arrays agree within an absolute tolerance."""
    got, expected = np.asarray(got, dtype=float), np.asarray(expected, dtype=float)
    gap = float(np.max(np.abs(got - expected))) if got.shape == expected.shape else float("inf")
    CHECKS.append(dict(check=name, values=got.size, largest_difference=gap, tolerance=tolerance, passed=gap <= tolerance))


def columns(kind):
    return {f"{kind}_{m}": label for m, label in MODELS.items()}


def read(name):
    return pd.read_csv(DATA / name, dtype={"region": str})


def expected(name):
    return pd.read_csv(EXPECTED / name)


def count_changes(errors, first, second, by=("pollutant",)):
    """Pairs that differ in order between two weightings, counted per group."""
    out = {}
    for key, part in errors.groupby(list(by), sort=False):
        table = part.pivot(index="model", columns="weights", values="error").loc[list(MODELS.values())]
        out[key if len(key) > 1 else key[0]] = len(gw.order_changes(table[first], table[second]))
    return out


def benchmark(scores, out):
    """MAE table, all 84 pairs and the pairs that change order."""
    mae = gw.rank_models(scores, columns("mae"), by="pollutant")
    mae.to_csv(out / "table_mae.csv", index=False)
    pairs = gw.compare_pairs(scores, columns("mae"), by="pollutant")
    pairs.to_csv(out / "table_all_pairs.csv", index=False)

    ref = expected("all_pairs.csv")
    key = lambda d: [f"{p}|" + "|".join(sorted(x)) for p, *x in zip(d.pollutant, d.model_a, d.model_b)]
    got = pairs.assign(key=key(pairs)).set_index("key")
    ref = ref.assign(key=key(ref)).set_index("key").loc[got.index]
    turn = np.where(got.model_a == ref.model_a, 1, -1)
    for name in ("equal", "pooled", "shift"):
        lo, hi = ref[f"{name}_lo"], ref[f"{name}_hi"]
        check(f"84 pairs: {name}", got[name], turn * ref[name])
        check(f"84 pairs: {name} bounds", got[[f"{name}_lo", f"{name}_hi"]],
              np.c_[np.where(turn > 0, lo, -hi), np.where(turn > 0, hi, -lo)])
    check("84 pairs: leads", got[["equal_lead_pct", "pooled_lead_pct"]], ref[["equal_lead_pct", "pooled_lead_pct"]].mul(turn, axis=0))
    check("84 pairs: changes of order", got.changes_order, ref.changes_order)
    p = expected("shift_p_values.csv")
    p = p.assign(key=key(p)).set_index("key").loc[got.index]
    check("84 pairs: p values", got[["p_shift", "p_holm"]], p[["p_boot", "p_holm84"]])
    d = expected("order_disagreement.csv")
    d["key"] = [f"{q}|" + "|".join(sorted(x.split("|"))) for q, x in zip(d.pollutant, d.pair)]
    check("84 pairs: disagreeing resamples", got.resamples_disagreeing, d.set_index("key").loc[got.index].disagree)
    return pairs


def chance(scores, out):
    """Order changes when record counts are assigned to provinces at random."""
    rows = []
    for left in ((), ("İstanbul",), ("Ankara",), ("İstanbul", "Ankara")):
        r = gw.chance_of_changes(scores[~scores.region.isin(left)], columns("mae"), by="pollutant")
        shares = r.pop("distribution")
        r["expected_changes_low"], r["expected_changes_high"] = r.pop("expected_changes_95")
        rows.append({"left_out": " and ".join(left) or "none", **r})
        if not left:
            pd.DataFrame({"order_changes": range(len(shares)), "share": shares}).to_csv(out / "chance_distribution.csv", index=False)
            check("random counts: distribution", shares, expected("chance_distribution.csv").share)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table_chance.csv", index=False)
    names = ["observed_changes", "expected_changes", "observed_median_lead_change_pct", "expected_median_lead_change_pct",
             "p_median_lead_change", "observed_mean_lead_change_pct", "expected_mean_lead_change_pct", "p_mean_lead_change"]
    check("random counts: summary", table[names], expected("chance_sensitivity.csv").iloc[:, 1:])


def other_checks(scores, out):
    """Order changes under other weights, error measures, years and designs."""
    rows = {}
    table = scores.merge(read("province_population_area.csv"), on="region", validate="many_to_one")
    weights = {"pooled": "n", "population": "population_2025", "area": "area_km2"}
    main = gw.compare_weights(table, columns("mae"), weights, by="pollutant")
    station = gw.compare_weights(table, columns("station_mean_mae"), {"station": "stations"}, by="pollutant")
    errors = pd.concat([main, station[station.weights == "station"]])
    errors.to_csv(out / "errors_by_weight.csv", index=False)
    for a, b in (("equal", "pooled"), ("equal", "station"), ("equal", "population"), ("equal", "area"),
                 ("pooled", "station"), ("pooled", "population"), ("pooled", "area")):
        rows[f"{a} vs {b}"] = count_changes(errors, a, b)
    rmse = gw.compare_weights(table, columns("mse"), {"pooled": "n"}, by="pollutant", transform=np.sqrt)
    rows["rmse_equal vs rmse_pooled"] = count_changes(rmse, "equal", "pooled")
    relative = table.copy()
    relative[list(columns("mae"))] = table[list(columns("mae"))].div(table.mean_observed, axis=0)
    rows["relative_equal vs relative_pooled"] = count_changes(
        gw.compare_weights(relative, columns("mae"), {"pooled": "n"}, by="pollutant"), "equal", "pooled")
    yearly = count_changes(gw.compare_weights(read("region_mae_by_year.csv"), MODELS, {"pooled": "n"}, by=["pollutant", "year"]),
                           "equal", "pooled", ("pollutant", "year"))
    for (pollutant, year), k in yearly.items():
        rows.setdefault(f"year {year}", {})[pollutant] = k
    result = pd.DataFrame(rows).T
    ref = expected("checks_summary.csv").pivot(index="check", columns="pollutant", values="flips").loc[result.index, result.columns]
    check("other weights, measures and years", result, ref)

    mae = columns("mae")
    for name, part in (("without Istanbul", scores[scores.region != "İstanbul"]),):
        rows[name] = count_changes(gw.compare_weights(part, mae, {"pooled": "n"}, by="pollutant"), "equal", "pooled")
    folds = gw.compare_weights(read("station_fold_region_mae.csv"), MODELS, {"pooled": "n"}, by="pollutant")
    rows["stations withheld"] = count_changes(folds, "equal", "pooled")
    check("stations withheld", list(rows["stations withheld"].values()),
          expected("station_fold_summary.csv").set_index("pollutant").flips.loc[list(rows["stations withheld"])])
    result = pd.DataFrame(rows).T
    result["all"] = result.sum(axis=1)
    result.rename_axis("comparison").to_csv(out / "table_checks.csv")

    omitted = []
    for (pollutant,), part in scores.groupby(["pollutant"], sort=False):
        for region in part.region:
            e = gw.compare_weights(part[part.region != region], mae, {"pooled": "n"}).pivot(index="model", columns="weights", values="error")
            e = e.loc[list(mae.values())]
            omitted.append(dict(pollutant=pollutant, left_out=region, changes=len(gw.order_changes(e.equal, e.pooled)),
                                best_equal=e.equal.idxmin(), best_pooled=e.pooled.idxmin()))
    omitted = pd.DataFrame(omitted)
    omitted.to_csv(out / "leave_one_province_out.csv", index=False)
    ref = expected("leave_one_province_out.csv").set_index(["pollutant", "left_out"]).loc[list(zip(omitted.pollutant, omitted.left_out))]
    check("one province left out: changes", omitted.changes, ref.flips)
    check("one province left out: best method", (omitted.best_equal.values == ref.best_equal.values) &
          (omitted.best_pooled.values == ref.best_pooled.values), np.ones(len(omitted)))


def additional_tests(out):
    """LightGBM+IDW against IDW in 12 Turkish comparisons and one US test."""
    data = read("region_pairs.csv")
    # compare_pairs works on errors, so a table of gains is analyzed with the gain functions.
    rows = []
    for key, part in data.groupby(TEST, sort=False):
        boot = gw.bootstrap_gain(part.gain, part.n)
        loo = gw.leave_one_out(part.gain, part.n, part.region)
        gain = part.gain.to_numpy()
        row = dict(zip(TEST, key), regions=len(part), records=int(part.n.sum()), effective_regions=gw.effective_regions(part.n))
        for name, value in (("equal", gw.weighted_gain(gain, part.n, 0)), ("pooled", gw.weighted_gain(gain, part.n, 1)),
                            ("shift", gw.shift(gain, part.n))):
            row[name] = value
            row[f"{name}_lo"], row[f"{name}_hi"] = gw.percentile_interval(boot[name])
        row["shift_bca_lo"], row["shift_bca_hi"] = gw.bca_interval(boot["shift"], row["shift"], loo["shift"])
        row["leave_one_min"], row["leave_one_max"] = loo["shift"].min(), loo["shift"].max()
        row["p_shift"] = gw.bootstrap_p(boot["shift"])
        row.update(gw.chance_test(gain, part.n))
        rows.append(row)
    table = pd.DataFrame(rows)
    table["p_holm"], table["p_shift_perm_holm"] = gw.holm(table.p_shift), gw.holm(table.p_shift_perm)
    table.to_csv(out / "table_additional_tests.csv", index=False)
    ref = expected("weight_uncertainty.csv")
    names = ["regions", "records", "equal", "equal_lo", "equal_hi", "pooled", "pooled_lo", "pooled_hi", "shift", "shift_lo", "shift_hi",
             "leave_one_min", "leave_one_max"]
    check("13 tests: gains and bounds", table[names], ref[names])
    ref = expected("robustness.csv")
    check("13 tests: BCa bounds", table[["shift_bca_lo", "shift_bca_hi"]], ref[["bca_lo", "bca_hi"]], 1e-6)
    check("13 tests: effective regions", table.effective_regions, ref.neff_1)
    check("13 tests: Holm p values", table.p_holm, ref.holm_boot_pct)

    us = data[data.network == "US"].copy()
    division = {s: k for k, v in DIVISIONS.items() for s in v.split()}
    boot = gw.bootstrap_gain(us.gain, us.n, blocks=us.region.map(division).to_numpy())
    bounds = gw.percentile_interval(boot["shift"])
    pd.DataFrame([dict(test="US-2025", blocks="census divisions", shift=gw.shift(us.gain, us.n), lo=bounds[0], hi=bounds[1])]
                 ).to_csv(out / "us_division_bootstrap.csv", index=False)
    # The reference used another random stream, so only Monte Carlo agreement is expected.
    check("US: census-division bounds", bounds, ref.loc[ref.cmp == "US PM10", ["blk_lo", "blk_hi"]].iloc[0], 0.02)
    without = gw.leave_one_out(us.gain, us.n, us.region)
    without.to_csv(out / "us_leave_one_state_out.csv")
    return table


def check_chance(name, got, group):
    """Compare the chance test of one group of comparisons with the reference."""
    ref = expected("chance_limit.csv")
    extra = expected("studentized_test.csv").rename(columns={"model_a": "a", "model_b": "b"})
    ref = ref.join(extra[["t", "count_cv", "p_shift_perm"]])
    if (ref[["set", "pollutant", "model_a"]].to_numpy() != extra[["set", "pollutant", "a"]].to_numpy()).any():
        raise ValueError("reference files are not aligned")
    ref = ref[ref["set"] == group]
    if group == "additional":
        turn = np.ones(len(got))
    else:
        label = lambda d, names: ["|".join([p, *sorted((names[a], names[b]))]) for p, a, b in zip(d.pollutant, d.model_a, d.model_b)]
        columns_ = MODELS if group == "benchmark" else {m: m for m in set(ref.model_a) | set(ref.model_b)}
        got = got.assign(key=label(got, {m: m for m in set(got.model_a) | set(got.model_b)})).set_index("key")
        ref = ref.assign(key=label(ref, columns_)).set_index("key").loc[got.index]
        turn = np.where([columns_[m] for m in ref.model_a] == got.model_a, 1, -1)
    check(f"{name}: gains", got[["equal", "pooled", "shift"]], ref[["equal", "pooled", "shift"]].mul(turn, axis=0))
    names = ["chance_sd", "lead_ratio", "share_changing", "p_chance"]
    check(f"{name}: chance variation", got[names + ["count_cv"]], ref[names + ["count_cv"]])
    check(f"{name}: t statistic", got.t, ref.t * turn)
    check(f"{name}: studentized test", got.p_shift_perm, ref.p_shift_perm)
    formula = [NormalDist().cdf(-x) for x in got.lead_ratio]
    return dict(comparisons=name, pairs=len(got), changes=int((np.sign(got.equal) != np.sign(got.pooled)).sum()),
                expected_permutation=got.share_changing.sum(), expected_formula=sum(formula),
                p_below_005=int((got.p_shift_perm < .05).sum()), smallest_holm_p=got.p_shift_perm_holm.min())


def wells(out):
    """Second application: sonic log prediction in withheld Norwegian wells."""
    data = read("well_scores.csv").assign(pollutant="DTC")
    names = [c.removeprefix("mae_") for c in data if c.startswith("mae_")]
    mae = {f"mae_{m}": m for m in names}
    gw.rank_models(data, mae).to_csv(out / "wells_mae.csv", index=False)
    pairs = gw.compare_pairs(data, mae, by="pollutant")
    pairs.to_csv(out / "wells_pairs.csv", index=False)
    r = gw.chance_of_changes(data, mae)
    r.pop("distribution")
    r["expected_changes_low"], r["expected_changes_high"] = r.pop("expected_changes_95")
    pd.DataFrame([r]).to_csv(out / "wells_chance.csv", index=False)
    return pairs


def neighbors(out):
    """Moran's I of log counts and gains, for provinces and wells."""
    parts = []
    for name, scores, places in (("provinces", "region_scores_full.csv", "province_coordinates.csv"),
                                 ("wells", "well_scores.csv", "well_coordinates.csv")):
        target = out / f"neighbor_similarity_{name}.csv"
        neighbor_similarity.main(DATA / scores, DATA / places, target)
        parts.append(pd.read_csv(target))
    got = pd.concat(parts).set_index("pollutant")
    check("similarity of neighboring regions", got, expected("neighbor_similarity.csv").set_index("pollutant").loc[got.index, got.columns])


def compare_tables(name, got, ref, tolerance=1e-9):
    """Compare all columns of two tables; text must be identical."""
    numbers = ref.select_dtypes("number").columns
    text = [c for c in ref.columns if c not in numbers]
    same = list(got.columns) == list(ref.columns) and got[text].astype(str).to_numpy().tolist() == ref[text].astype(str).to_numpy().tolist()
    check(name, got[numbers] if same else [np.nan], ref[numbers], tolerance)


def added_checks(out):
    """Joint test, years, record caps, fold effect, and the wells scored by formation and by group."""
    v3_checks.main(DATA, out)
    yearly_reversed_pairs.main(DATA, out / "yearly_reversed_pairs.csv")
    for name, title in (("joint_test", "joint test"), ("yearly_above_2", "years: pairs with a ratio above 2"),
                        ("yearly_calibration", "years: calibration"),
                        ("yearly_reversed_pairs", "years: reversed pairs"), ("record_caps_air", "record caps"),
                        ("fold_effect_air", "fold effect")):
        compare_tables(title, pd.read_csv(out / f"{name}.csv"), expected(f"{name}.csv"))
    ref, rows = expected("formation_summary.csv"), []
    for label, name in (("formations", "formation_scores.csv"), ("groups", "group_scores.csv")):
        table = read(name)
        for kind in ("mae_", "mse_"):
            summary, pairs, _ = formations.summary(table, kind)
            rows.append(dict(seed=42, set=label, error=kind[:3], **summary))
            if label == "formations" and kind == "mae_":
                pairs.to_csv(out / "formation_pairs.csv", index=False)
                # Scores are stored in single precision.
                compare_tables("formations: pairs", pairs.reset_index(drop=True), expected("formation_pairs.csv"), 1e-5)
    got = pd.DataFrame(rows)
    got.to_csv(out / "formation_summary.csv", index=False)
    ref = ref[(ref.seed == 42) & ref["set"].isin(["formations", "groups"])]
    compare_tables("formations and groups: summary", got, ref.reset_index(drop=True), 1e-5)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--output", type=Path, default=HERE / "output")
    cli.add_argument("--no-figures", action="store_true")
    args = cli.parse_args()
    out, start = args.output, time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    scores = read("region_scores_full.csv")
    pairs = benchmark(scores, out)
    years = gw.compare_weights(read("region_mae_by_year.csv").query("year <= 2025"), MODELS, {"pooled": "n"}, by=["pollutant", "year"])
    changed = pairs[pairs.changes_order].copy()
    changed["years"] = [sum((r.model_a, r.model_b) in gw.order_changes(e.equal, e.pooled) for _, e in (
        (y, g.pivot(index="model", columns="weights", values="error").loc[list(MODELS.values())])
        for y, g in years[years.pollutant == r.pollutant].groupby("year"))) for r in changed.itertuples()]
    changed.to_csv(out / "table_order_changes.csv", index=False)
    chance(scores, out)
    other_checks(scores, out)
    tests = additional_tests(out)
    summary = pd.DataFrame([check_chance("benchmark", pairs, "benchmark"), check_chance("wells", wells(out), "wells"),
                            check_chance("additional tests", tests, "additional")])
    neighbors(out)
    added_checks(out)
    summary.to_csv(out / "table_chance_test.csv", index=False)
    more, stored = further_data.table(), further_data.expected()
    more.to_csv(out / "table_further_data.csv", index=False)
    ranges = reference_range.table()
    ranges.to_csv(out / "table_reference_range.csv", index=False)
    reference_range.totals().to_csv(out / "table_reference_total.csv", index=False)
    reference_range.best_method().to_csv(out / "table_best_method.csv", index=False)
    benchmarks = pd.read_csv(further_data.RESULTS / "analysis/benchmarks.csv").query("level == 'primary' and dropped == 'none'").set_index(["data", "target", "error"])
    part = ranges[~ranges.data.isin(["air quality", "sonic logs"])]
    stored_ranges = benchmarks.loc[list(zip(part.data, part.target, part.error))]
    check("further data sets: reversed pairs per target", part.reversed, stored_ranges.reversed)
    check("further data sets: expected reversals per target", part.expected, stored_ranges.expected_random, 0.1)
    check("further data sets: pairs, reversed and above each limit", more[more.columns[2:]], stored[more.columns[2:]])
    if not args.no_figures:
        subprocess.run([sys.executable, str(HERE / "figures.py"), str(out)], check=True)
    result = pd.DataFrame(CHECKS)
    result.to_csv(out / "verification.csv", index=False)
    print(result.to_string(index=False))
    print("\n" + summary.round(3).to_string(index=False))
    print(f"\n{len(pairs)} benchmark pairs, {len(changed)} change order; {len(tests)} additional tests, "
          f"{int((np.sign(tests.equal) != np.sign(tests.pooled)).sum())} change sign")
    print(f"{time.perf_counter() - start:.0f} s. Results are in {out}")
    if not result.passed.all():
        sys.exit("Some values differ from reproduce/expected.")


if __name__ == "__main__":
    main()
