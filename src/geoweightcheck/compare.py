"""Comparison of every pair of models under equal-region and pooled weights."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .core import _clean, _labels, _total, crossings, effective_regions, leave_one_out, weighted_gain
from .resampling import (DRAWS, SEED, _check_draws, _check_level, bca_interval, bootstrap_p, chance_test, holm,
                         percentile_interval, permuted_weights, resample_counts)


def _groups(table, by):
    by = [by] if isinstance(by, str) else list(by or [])
    if not by:
        yield {}, table
        return
    absent = set(by) - set(table.columns)
    if absent:
        raise KeyError(f"columns not found: {sorted(absent)}")
    if table[by].isna().any().any():
        raise ValueError("grouping columns must not contain missing values")
    for key, part in table.groupby(by, sort=False, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        yield dict(zip(by, key)), part


def _errors(part, models, count, region):
    absent = {count, region, *models} - set(part.columns)
    if absent:
        raise KeyError(f"columns not found: {sorted(absent)}")
    if part[region].isna().any():
        raise ValueError(f"missing values in {region!r}")
    if part[region].duplicated().any():
        raise ValueError(f"duplicate values in {region!r}; use by= to separate comparisons")
    return _clean(part[list(models)].to_numpy(), part[count].to_numpy())


def rank_models(table, models, count="n", region="region", by=None):
    """Equal-region and pooled error of every model, with ranks (1 is the lowest error)."""
    models, rows = _labels(models), []
    for key, part in _groups(table, by):
        errors, n = _errors(part, models, count, region)
        out = pd.DataFrame({"model": list(models.values()), "equal": errors.mean(0),
                            "pooled": np.average(errors, axis=0, weights=n)})
        for name in ("equal", "pooled"):
            out[f"rank_{name}"] = out[name].rank(method="min").astype(int)
        out["regions"], out["records"] = len(n), _total(n)
        out["effective_regions"] = effective_regions(n)
        for k, v in reversed(key.items()):
            out.insert(0, k, v)
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def compare_pairs(table, models, count="n", region="region", by=None, *, draws=DRAWS,
                  seed=SEED, blocks=None, interval="percentile", level=0.95):
    """Compare every pair of models under both weightings.

    A gain is the error of ``model_b`` minus the error of ``model_a``, so a
    positive value favors ``model_a``. All pairs in a group use the same draws.

    Parameters
    ----------
    table : DataFrame with one row per region (and per group) and one error column per model.
    models : list of error columns, or a dict mapping column to label.
    count, region : names of the record-count and region columns.
    by : optional column name(s); each group is compared separately.
    blocks : optional column whose values are resampled as whole blocks.
    interval : ``"percentile"`` or ``"bca"``. BCa resamples single regions and
        cannot be combined with ``blocks``.

    Returns
    -------
    DataFrame with one row per pair. ``changes_order`` is true when the two
    averages favor different models and ``resamples_disagreeing`` is the share of
    bootstrap draws in which they do. Columns
    from ``t`` to ``p_shift_perm`` come from ``chance_test``; ``p_shift_perm`` is
    the recommended p value of the shift. ``p_shift`` is the bootstrap p value.
    Columns ending in ``_holm`` are adjusted over all rows.
    """
    if interval not in ("percentile", "bca"):
        raise ValueError("interval must be 'percentile' or 'bca'")
    if interval == "bca" and blocks is not None:
        raise ValueError("BCa intervals are not available with blocks")
    _check_level(level)
    models, rows = _labels(models), []
    if len(models) < 2:
        raise ValueError("at least two models are needed")
    for key, part in _groups(table, by):
        errors, n = _errors(part, models, count, region)
        names = list(models.values())
        w = resample_counts(len(n), draws, seed, None if blocks is None else part[blocks].to_numpy())
        size, records = w.sum(1), w @ n
        permuted = permuted_weights(n, draws, seed)
        mean_equal, mean_pooled = errors.mean(0), np.average(errors, axis=0, weights=n)
        n_eff = effective_regions(n)
        for a, b in itertools.combinations(range(len(names)), 2):
            gain = errors[:, b] - errors[:, a]
            equal, pooled = gain.mean(), np.average(gain, weights=n)
            boot = {"equal": w @ gain / size, "pooled": w @ (n * gain) / records}
            boot["shift"] = boot["pooled"] - boot["equal"]
            point = {"equal": equal, "pooled": pooled, "shift": pooled - equal}
            jack = leave_one_out(gain, n) if interval == "bca" else None
            cross = crossings(gain, n, 101)
            row = {**key, "model_a": names[a], "model_b": names[b], "regions": len(n),
                   "records": _total(n), "effective_regions": n_eff}
            for name, value in point.items():
                bounds = (percentile_interval(boot[name], level) if interval == "percentile"
                          else bca_interval(boot[name], value, jack[name], level))
                row[name], row[f"{name}_lo"], row[f"{name}_hi"] = float(value), *bounds
            row["equal_lead_pct"] = 200 * equal / (mean_equal[a] + mean_equal[b])
            row["pooled_lead_pct"] = 200 * pooled / (mean_pooled[a] + mean_pooled[b])
            row["changes_order"] = bool(np.sign(equal) != np.sign(pooled))
            row["crossing_gamma"] = float(cross[0]) if len(cross) else float("nan")
            row["resamples_disagreeing"] = float(np.mean(np.sign(boot["equal"]) != np.sign(boot["pooled"])))
            row["regions_favoring_a"] = int((gain > 0).sum())
            row.update(chance_test(gain, n, weights=permuted))
            row["p_shift"] = bootstrap_p(boot["shift"])
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_shift_perm_holm"] = holm(out["p_shift_perm"])
    out["p_holm"] = holm(out["p_shift"])
    return out


def compare_weights(table, models, weights, region="region", by=None, transform=None):
    """Error of every model under any set of named regional weights.

    ``weights`` maps a label to a column of ``table`` (for example population
    or area). The label ``equal`` is added with the same weight for each region. ``transform`` is applied to the averages: use
    ``numpy.sqrt`` with mean squared error columns to obtain the RMSE.
    """
    models, rows = _labels(models), []
    weights = dict(weights)
    if "equal" in weights:
        raise ValueError("the label 'equal' is reserved")
    for key, part in _groups(table, by):
        errors, _ = _errors(part, models, next(iter(weights.values())), region) if weights else _errors(
            part.assign(_one=1.0), models, "_one", region)
        columns = {"equal": np.ones(len(part)),
                   **{label: part[column].to_numpy(float) for label, column in weights.items()}}
        for label, w in columns.items():
            values, w = _clean(errors, w)
            average = np.average(values, axis=0, weights=w)
            for name, value in zip(models.values(), average if transform is None else transform(average)):
                rows.append({**key, "weights": label, "model": name, "error": float(value)})
    out = pd.DataFrame(rows)
    keys = [*([by] if isinstance(by, str) else list(by or [])), "weights"]
    out["rank"] = out.groupby(keys, sort=False)["error"].rank(method="min").astype(int)
    return out


def order_changes(first, second):
    """Pairs of models whose order differs between two sets of errors.

    ``first`` and ``second`` are Series indexed by model. Returns a list of label pairs.
    """
    first, second = pd.Series(first), pd.Series(second)
    if not first.index.is_unique or set(first.index) != set(second.index):
        raise ValueError("both inputs must hold the same models once")
    second = second[first.index]
    return [(a, b) for a, b in itertools.combinations(first.index, 2)
            if np.sign(first[b] - first[a]) != np.sign(second[b] - second[a])]


def chance_of_changes(table, models, count="n", region="region", by=None, *, draws=DRAWS, seed=SEED):
    """Order changes and lead changes expected when counts are assigned to regions at random.

    Record counts are permuted across the regions of each group, with the same
    permutation for all pairs. The lead of a pair is its error difference as a
    percentage of the mean error of the two models under the same weights. The
    result compares the observed number of order changes, and the median and
    mean absolute change in lead between the two weightings, with the permuted
    values. P values are one-sided. ``distribution`` gives the share of
    permutations with 0, 1, 2, ... order changes.
    """
    models = _labels(models)
    if len(models) < 2:
        raise ValueError("at least two models are needed")
    _check_draws(draws)
    a, b = map(list, zip(*itertools.combinations(range(len(models)), 2)))

    def lead(m):
        return 200 * (m[..., b] - m[..., a]) / (m[..., b] + m[..., a])

    rng = np.random.default_rng(seed)
    null_changes, null_sizes, seen_changes, seen_sizes = 0, [], 0, []
    for _, part in _groups(table, by):
        errors, n = _errors(part, models, count, region)
        equal = lead(errors.mean(0))
        order = np.argsort(rng.random((draws, len(n))), axis=1)
        null, seen = lead(n[order] @ errors / n.sum()), lead(np.average(errors, axis=0, weights=n))
        null_changes = null_changes + (np.sign(null) != np.sign(equal)).sum(1)
        seen_changes += int((np.sign(seen) != np.sign(equal)).sum())
        null_sizes.append(np.abs(null - equal))
        seen_sizes.append(np.abs(seen - equal))
    sizes, seen = np.hstack(null_sizes), np.hstack(seen_sizes)
    out = {"pairs": len(seen), "observed_changes": seen_changes, "expected_changes": float(null_changes.mean()),
           "expected_changes_95": np.quantile(null_changes, [.025, .975]).tolist(),
           "p_changes": float((1 + (null_changes >= seen_changes).sum()) / (draws + 1))}
    for name, f in (("median", np.median), ("mean", np.mean)):
        null, value = f(sizes, axis=1), float(f(seen))
        out[f"observed_{name}_lead_change_pct"] = value
        out[f"expected_{name}_lead_change_pct"] = float(null.mean())
        out[f"p_{name}_lead_change"] = float((1 + (null >= value).sum()) / (draws + 1))
    out["distribution"] = (np.bincount(null_changes) / draws).tolist()
    return out


def joint_shift_test(table, models, count="n", region="region", by=None, *, alpha=0.05, draws=DRAWS, seed=SEED):
    """Joint permutation test of the shifts of all pairs of models.

    Counts the pairs whose studentized permutation p value is at most ``alpha``
    and compares that number with its distribution when record counts are
    assigned to regions at random. All pairs of a group share the assignments, so
    the dependence between pairs with a common model is kept. Groups are
    assigned independently, also when they contain the same regions.

    Returns a dict with the number of ``pairs``, the number ``significant``, the
    number ``expected`` at random, the one-sided ``p`` value, and ``groups``, a list with the same
    values for each group. Pairs whose gains or counts do not vary are never
    significant. Random numbers are drawn group by group in table order, so a
    different order of rows gives slightly different p values.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    models = _labels(models)
    if len(models) < 2:
        raise ValueError("at least two models are needed")
    _check_draws(draws)
    allowed = int(alpha * (draws + 1) + 1e-9)
    if allowed < 1:
        raise ValueError("too few draws for this alpha")
    rng = np.random.default_rng(seed)

    def summary(seen, null, pairs):
        return {"pairs": pairs, "significant": int(seen), "expected": float(null.mean()),
                "p": float((1 + (null >= seen).sum()) / (draws + 1))}

    total, null_total, pairs_total, groups = 0, np.zeros(draws, dtype=int), 0, []
    for key, part in _groups(table, by):
        errors, n = _errors(part, models, count, region)
        c = n / n.mean() - 1
        w = c[np.argsort(rng.random((draws, len(n))), axis=1)]
        w2, null, seen, pairs = w ** 2, np.zeros(draws, dtype=int), 0, 0
        for a, b in itertools.combinations(range(errors.shape[1]), 2):
            gain = errors[:, b] - errors[:, a]
            pairs += 1
            if gain.std() <= 1e-12 * np.abs(gain).max() or c.std() <= 1e-12:
                continue
            e = gain - gain.mean()
            scale = np.sqrt(np.append(w2 @ e ** 2, c ** 2 @ e ** 2))
            stat = np.abs(np.append(w @ e, c @ e))
            stat = np.divide(stat, scale, out=np.zeros(draws + 1), where=scale > 0)
            # A value has p <= alpha if at most ``allowed`` values, itself included, reach it.
            beyond = stat > np.partition(stat, draws - allowed)[draws - allowed] * (1 + 1e-12)
            null += beyond[:-1]
            seen += int(beyond[-1])
        groups.append({**key, **summary(seen, null, pairs)})
        total, null_total, pairs_total = total + seen, null_total + null, pairs_total + pairs
    return {**summary(total, null_total, pairs_total), "groups": groups}


def gain_profile(gains, counts, gammas=None, *, draws=DRAWS, seed=SEED, level=0.95):
    """Weighted gain with resampling bounds along a grid of gamma values."""
    _check_level(level)
    gammas = np.linspace(0, 1, 41) if gammas is None else np.asarray(gammas, dtype=float)
    gains, counts = _clean(gains, counts)
    w = resample_counts(len(gains), draws, seed)
    power = (counts / counts.max())[:, None] ** gammas
    boot = w @ (power * gains[:, None]) / (w @ power)
    tail = (1 - level) / 2
    lo, hi = np.quantile(boot, [tail, 1 - tail], axis=0)
    return pd.DataFrame({"gamma": gammas, "gain": weighted_gain(gains, counts, gammas), "lo": lo, "hi": hi,
                         "effective_regions": [effective_regions(counts, g) for g in gammas]})
