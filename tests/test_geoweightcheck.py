import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import geoweightcheck as gw

GAINS, COUNTS = np.array([2.0, -1.0, 0.5, -0.8]), np.array([100, 10, 20, 5])


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    base = rng.uniform(5, 15, 24)
    return pd.DataFrame({"region": [f"{i:02d}" for i in range(24)], "n": rng.integers(10, 900, 24),
                         "a": base, "b": base + rng.normal(0, 1, 24), "c": base + rng.normal(.2, 1, 24),
                         "group": np.repeat(["x", "y"], 12), "block": np.tile(list("pqrs"), 6)})


def test_endpoints_and_shift_identity():
    equal, pooled = gw.weighted_gain(GAINS, COUNTS, [0, 1])
    assert equal == pytest.approx(GAINS.mean())
    assert pooled == pytest.approx((GAINS * COUNTS).sum() / COUNTS.sum())
    assert gw.shift(GAINS, COUNTS) == pytest.approx(pooled - equal)


def test_scale_of_counts_does_not_matter():
    assert gw.weighted_gain(GAINS, COUNTS * 1e6, .5) == pytest.approx(gw.weighted_gain(GAINS, COUNTS, .5))


def test_no_shift_with_equal_counts_or_equal_gains():
    assert gw.shift(GAINS, np.full(4, 7)) == pytest.approx(0)
    assert gw.shift(np.full(4, 3.0), COUNTS) == pytest.approx(0)


def test_effective_regions():
    assert gw.effective_regions([5, 5, 5]) == pytest.approx(3)
    assert gw.effective_regions(COUNTS, 0) == pytest.approx(4)
    assert gw.effective_regions([1e9, 1, 1]) == pytest.approx(1, abs=1e-6)


def test_crossing_is_a_zero_of_the_profile():
    gain, n = np.array([3.0, -1, -1, -1.5]), [500, 10, 10, 10]
    found = gw.crossings(gain, n)
    assert len(found) == 1
    assert gw.weighted_gain(gain, n, found[0]) == pytest.approx(0, abs=1e-5)
    assert len(gw.crossings(np.abs(gain), n)) == 0


def test_leave_one_out_matches_recalculation():
    out = gw.leave_one_out(GAINS, COUNTS, list("wxyz"))
    keep = np.arange(4) != 0
    assert out.loc["w", "equal"] == pytest.approx(GAINS[keep].mean())
    assert out.loc["w", "pooled"] == pytest.approx(np.average(GAINS[keep], weights=COUNTS[keep]))


def test_bootstrap_matches_direct_resampling():
    draw = np.random.default_rng(42).integers(4, size=(500, 4))
    boot = gw.bootstrap_gain(GAINS, COUNTS, draws=500)
    direct = (GAINS[draw] * COUNTS[draw]).sum(1) / COUNTS[draw].sum(1)
    np.testing.assert_allclose(boot["pooled"], direct)
    np.testing.assert_allclose(boot["equal"], GAINS[draw].mean(1))


def test_block_resampling_keeps_blocks_together():
    w = gw.resample_counts(6, 200, 1, blocks=list("aabbcc"))
    assert (w[:, 0] == w[:, 1]).all() and (w[:, 2] == w[:, 3]).all()
    assert (w[:, ::2].sum(1) == 3).all()


def test_holm():
    np.testing.assert_allclose(gw.holm([.01, .04, .03]), [.03, .06, .06])
    np.testing.assert_allclose(gw.holm([.9, .8]), [1, 1])
    assert gw.holm([]).size == 0


def test_bca_equals_percentile_for_symmetric_case():
    values = np.linspace(-1, 1, 2001)
    lo, hi = gw.bca_interval(values, 0.0, [-1, 0, 1])
    assert (lo, hi) == pytest.approx(gw.percentile_interval(values), abs=2e-3)


def test_compare_pairs(table):
    out = gw.compare_pairs(table, ["a", "b", "c"], draws=300)
    assert len(out) == 3
    first = out.iloc[0]
    gain = table.b - table.a
    assert first.equal == pytest.approx(gain.mean())
    assert first.pooled == pytest.approx(np.average(gain, weights=table.n))
    assert first.changes_order == (np.sign(first.equal) != np.sign(first.pooled))
    assert (out.p_holm >= out.p_shift).all()


def test_groups_are_analyzed_separately(table):
    out = gw.compare_pairs(table, ["a", "b"], by="group", draws=200)
    alone = gw.compare_pairs(table[table.group == "y"], ["a", "b"], draws=200).iloc[0]
    assert out[out.group == "y"].iloc[0].equal_lo == alone.equal_lo


def test_order_changes_agree_with_pairs(table):
    errors = gw.compare_weights(table, ["a", "b", "c"], {"pooled": "n"}).pivot(index="model", columns="weights", values="error")
    changed = {frozenset(p) for p in gw.order_changes(errors["equal"], errors["pooled"])}
    pairs = gw.compare_pairs(table, ["a", "b", "c"], draws=50)
    assert changed == {frozenset(p) for p in pairs.loc[pairs.changes_order, ["model_a", "model_b"]].to_numpy()}


def test_rmse_transform(table):
    out = gw.compare_weights(table, ["a"], {"pooled": "n"}, transform=np.sqrt).set_index("weights").error
    assert out["pooled"] == pytest.approx(np.sqrt(np.average(table.a, weights=table.n)))


def test_ranks(table):
    out = gw.rank_models(table, {"a": "A", "b": "B"})
    assert out.loc[out.equal.idxmin(), "rank_equal"] == 1
    assert set(out.model) == {"A", "B"}


def test_chance_with_equal_counts_never_changes_order(table):
    out = gw.chance_of_changes(table.assign(n=10), ["a", "b", "c"], draws=100)
    assert out["observed_changes"] == 0 and out["expected_changes"] == 0
    assert sum(out["distribution"]) == pytest.approx(1)


def test_regional_scores_use_matched_records():
    data = pd.DataFrame({"r": list("aabb"), "y": [1.0, 2, 3, 4], "m": [2.0, 2, np.nan, 5], "k": [1.0, 4, 3, 4]})
    out = gw.regional_scores(data, "y", ["m", "k"], "r").set_index("r")
    assert out.n.tolist() == [2, 1]
    assert out.mae_m.tolist() == [.5, 1]
    assert out.mse_k.tolist() == [2, 0]


def test_profile_ends_match(table):
    gain = table.b - table.a
    p = gw.gain_profile(gain, table.n, [0, 1], draws=200)
    assert p.gain.iloc[1] - p.gain.iloc[0] == pytest.approx(gw.shift(gain, table.n))
    assert (p.lo <= p.hi).all()


@pytest.mark.parametrize("change", [dict(n=0), dict(a=np.nan), dict(region="same")])
def test_bad_tables_are_rejected(table, change):
    with pytest.raises(ValueError):
        gw.compare_pairs(table.assign(**change), ["a", "b"], draws=10)


def test_bad_arguments(table):
    with pytest.raises(KeyError):
        gw.compare_pairs(table, ["a", "missing"])
    with pytest.raises(ValueError):
        gw.compare_pairs(table, ["a", "b"], blocks="block", interval="bca")
    with pytest.raises(ValueError):
        gw.compare_pairs(table, ["a"])


def test_chance_sd_is_exact_over_all_assignments():
    shifts = [gw.shift(GAINS, COUNTS[list(o)]) for o in itertools.permutations(range(4))]
    assert gw.chance_sd(GAINS, COUNTS) == pytest.approx(np.std(shifts))
    exact = np.mean(np.abs(shifts) >= abs(gw.shift(GAINS, COUNTS)) - 1e-12)
    assert gw.chance_test(GAINS, COUNTS)["p_chance"] == pytest.approx(exact, abs=.015)


def test_studentized_p_value_over_all_assignments():
    c, e = COUNTS - COUNTS.mean(), GAINS - GAINS.mean()
    stat = lambda x: x @ e / np.sqrt(x ** 2 @ e ** 2)
    values = [stat(c[list(o)]) for o in itertools.permutations(range(4))]
    exact = np.mean(np.abs(values) >= abs(stat(c)) - 1e-12)
    assert gw.chance_test(GAINS, COUNTS)["p_shift_perm"] == pytest.approx(exact, abs=.015)


def test_lead_ratio_identity():
    out = gw.chance_test(GAINS, COUNTS, draws=10)
    assert out["lead_ratio"] == pytest.approx(abs(out["t"]) / out["count_cv"])
    assert out["count_cv"] == pytest.approx(np.std(COUNTS) / np.mean(COUNTS))


def test_chance_test_without_variation():
    for gains, counts in ((GAINS, np.full(4, 7)), (np.full(4, .1), COUNTS)):
        out = gw.chance_test(gains, counts, draws=50)
        assert out["p_chance"] == out["p_shift_perm"] == 1 and out["share_changing"] == 0 and np.isnan(out["lead_ratio"])


def test_pairs_use_the_chance_test(table):
    row = gw.compare_pairs(table, ["a", "b"], draws=300).iloc[0]
    alone = gw.chance_test(table.b - table.a, table.n, draws=300)
    assert {k: row[k] for k in alone} == pytest.approx(alone)


def test_exact_rule_for_a_change_of_order():
    rng = np.random.default_rng(1)
    changed = 0
    for _ in range(300):
        n, d = rng.lognormal(0, 1.2, 12), rng.normal(.2, 1, 12)
        out = gw.chance_test(d, n, draws=1)
        assert out["correlation"] == pytest.approx(np.corrcoef(n, d)[0, 1])
        assert out["critical_correlation"] == pytest.approx(out["lead_ratio"] / np.sqrt(11))
        against = out["correlation"] * d.mean() < 0 and abs(out["correlation"]) > out["critical_correlation"]
        assert against == (d.mean() * np.average(d, weights=n) < 0)
        changed += against
    assert 0 < changed < 300


def test_no_assignment_changes_the_order_above_one():
    counts, gains = np.array([10, 11, 12, 13]), np.array([1.0, 1.4, .8, 1.2])
    out = gw.chance_test(gains, counts, draws=500)
    assert out["critical_correlation"] > 1 and out["share_changing"] == 0


def test_joint_shift_test(table):
    out = gw.joint_shift_test(table, ["a", "b", "c"], by="group", draws=999)
    single = gw.compare_pairs(table, ["a", "b", "c"], by="group", draws=5000)
    assert out["pairs"] == 6 and [g["group"] for g in out["groups"]] == ["x", "y"]
    assert out["significant"] == sum(g["significant"] for g in out["groups"]) == (single.p_shift_perm <= .05).sum()
    assert out["expected"] == pytest.approx(.05 * 6, abs=.02)
    assert out == gw.joint_shift_test(table, ["a", "b", "c"], by="group", draws=999)


def test_joint_shift_test_finds_a_relation_and_ignores_constant_gains(table):
    related = table.assign(b=table.a + .01 * table.n, c=table.a + 1)
    out = gw.joint_shift_test(related, ["a", "b", "c"], draws=999)
    assert out["significant"] == 2 and out["p"] <= .05
    assert gw.joint_shift_test(related.assign(n=5), ["a", "b"], draws=999)["p"] == 1
    with pytest.raises(ValueError):
        gw.joint_shift_test(table, ["a", "b"], draws=10)


COMPARISONS = [gw.rank_models, gw.compare_pairs, gw.chance_of_changes, gw.joint_shift_test]


@pytest.mark.parametrize("function", COMPARISONS)
def test_missing_group_is_an_error(table, function):
    with pytest.raises(ValueError, match="grouping"):
        function(table.assign(group=[None, *table.group[1:]]), ["a", "b"], by="group")


@pytest.mark.parametrize("function", COMPARISONS)
def test_missing_region_is_an_error(table, function):
    with pytest.raises(ValueError, match="missing values in 'region'"):
        function(table.assign(region=[None, *table.region[1:]]), ["a", "b"])


def test_missing_block_is_an_error(table):
    for missing in (None, np.nan):
        with pytest.raises(ValueError, match="blocks"):
            gw.compare_pairs(table.assign(block=[missing, *table.block[1:]]), ["a", "b"], blocks="block", draws=50)


def test_models_with_the_same_label_are_an_error(table):
    records = pd.DataFrame({"y": 1.0, "p1": 2.0, "p2": 5.0, "region": [1, 1, 2, 2]})
    with pytest.raises(ValueError, match="unique"):
        gw.regional_scores(records, "y", {"p1": "M", "p2": "M"}, "region")
    with pytest.raises(ValueError, match="unique"):
        gw.compare_pairs(table, {"a": "M", "b": "M"})


def test_invalid_draws_and_level(table):
    gain = table.b - table.a
    for call in (lambda: gw.compare_pairs(table, ["a", "b"], draws=0), lambda: gw.chance_test(gain, table.n, draws=0),
                 lambda: gw.chance_of_changes(table, ["a", "b"], draws=0), lambda: gw.bootstrap_gain(gain, table.n, draws=-1),
                 lambda: gw.joint_shift_test(table, ["a", "b"], draws=0), lambda: gw.gain_profile(gain, table.n, draws=0)):
        with pytest.raises(ValueError, match="draws must be"):
            call()
    for level in (0, 1, 95):
        for call in (lambda: gw.compare_pairs(table, ["a", "b"], draws=50, level=level),
                     lambda: gw.compare_pairs(table, ["a", "b"], draws=50, level=level, interval="bca"),
                     lambda: gw.gain_profile(gain, table.n, draws=50, level=level)):
            with pytest.raises(ValueError, match="level must be"):
                call()


def test_records_keep_fractional_weights(table):
    weights = table.assign(n=table.n / 1000)
    for out in (gw.rank_models(weights, ["a", "b"]), gw.compare_pairs(weights, ["a", "b"], draws=50)):
        assert out.records.iloc[0] == pytest.approx(table.n.sum() / 1000)
    assert gw.compare_pairs(table, ["a", "b"], draws=50).records.dtype.kind == "i"


def test_command_line(table, tmp_path):
    source, target = tmp_path / "scores.csv", tmp_path / "pairs.csv"
    table.to_csv(source, index=False)
    run = lambda *a: subprocess.run([sys.executable, "-m", "geoweightcheck", *map(str, a)], capture_output=True, text=True)
    done = run("pairs", source, "--models", "a=First,b", "--blocks", "block", "--draws", 100, "-o", target)
    assert done.returncode == 0, done.stderr
    assert pd.read_csv(target).model_a.tolist() == ["First"]
    assert "pairs" in json.loads(run("chance", source, "--models", "a,b", "--draws", 50).stdout)
    assert run("rank", source, "--models", "a,b").returncode == 0
    bad = run("rank", source, "--models", "a,zzz")
    assert bad.returncode == 2 and "zzz" in bad.stderr


def test_plots(table):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from geoweightcheck.plotting import plot_leads, plot_profile, plot_regions
    gain = table.b - table.a
    assert plot_profile(gain, table.n, draws=50) is not None
    assert plot_regions(gain, table.n, table.region) is not None
    assert plot_leads(gw.compare_pairs(table, ["a", "b", "c"], draws=50)) is not None


def test_published_values():
    path = Path(__file__).resolve().parents[1] / "examples/us_pm10_state_scores.csv"
    if not path.exists():
        pytest.skip("example data not available")
    us = pd.read_csv(path, dtype={"region": str})
    out = gw.compare_pairs(us, ["fusion", "idw"]).iloc[0]
    got = [out[c] for c in ("equal", "pooled", "shift", "shift_lo", "shift_hi")]
    np.testing.assert_allclose(got, [.112, .530, .418, .032, .736], atol=6e-4)
