"""Region resampling, multiple-testing adjustment and a chance benchmark."""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from .core import _clean, chance_sd, shift

DRAWS = 20000
SEED = 42


def _check_draws(draws):
    if draws < 1:
        raise ValueError("draws must be at least 1")


def _check_level(level):
    if not 0 < level < 1:
        raise ValueError("level must be between 0 and 1, for example 0.95")


def resample_counts(n_regions, draws=DRAWS, seed=SEED, blocks=None):
    """Number of times each region appears in each bootstrap draw (draws x regions).

    With ``blocks``, whole blocks of regions are drawn, which allows for similar
    gains in neighboring regions.
    """
    _check_draws(draws)
    rng = np.random.default_rng(seed)
    if blocks is None:
        unit = np.arange(n_regions)
    else:
        if len(blocks) != n_regions:
            raise ValueError("blocks must have one entry per region")
        if pd.isna(np.asarray(blocks, dtype=object)).any():
            raise ValueError("blocks must not contain missing values")
        _, unit = np.unique(np.asarray(blocks), return_inverse=True)
    units = unit.max() + 1
    if units < 2:
        raise ValueError("at least two resampling units are needed")
    picked = rng.integers(units, size=(draws, units))
    flat = picked + np.arange(draws)[:, None] * units
    return np.bincount(flat.ravel(), minlength=draws * units).reshape(draws, units)[:, unit].astype(float)


def bootstrap_gain(gains, counts, draws=DRAWS, seed=SEED, blocks=None):
    """Joint bootstrap draws of the equal-region gain, the pooled gain and the shift."""
    gains, counts = _clean(gains, counts)
    w = resample_counts(len(gains), draws, seed, blocks)
    equal = w @ gains / w.sum(1)
    pooled = w @ (counts * gains) / (w @ counts)
    return {"equal": equal, "pooled": pooled, "shift": pooled - equal}


def percentile_interval(values, level=0.95):
    """Percentile interval of bootstrap draws."""
    _check_level(level)
    tail = (1 - level) / 2
    lo, hi = np.quantile(values, [tail, 1 - tail])
    return float(lo), float(hi)


def bca_interval(values, estimate, jackknife, level=0.95):
    """Bias-corrected and accelerated interval from draws and leave-one-out estimates."""
    _check_level(level)
    normal = NormalDist()
    values, jackknife = np.asarray(values), np.asarray(jackknife)
    below = (values < estimate).mean()
    if not 0 < below < 1:
        return float("nan"), float("nan")
    z0 = normal.inv_cdf(below)
    u = jackknife.mean() - jackknife
    spread = (u ** 2).sum()
    a = (u ** 3).sum() / (6 * spread ** 1.5) if spread > 0 else 0.0
    probs = []
    for tail in ((1 - level) / 2, (1 + level) / 2):
        z = z0 + normal.inv_cdf(tail)
        probs.append(normal.cdf(z0 + z / (1 - a * z)))
    lo, hi = np.quantile(values, probs)
    return float(lo), float(hi)


def bootstrap_p(values):
    """Two-sided bootstrap p value for a zero effect."""
    values = np.asarray(values)
    tail = min((values <= 0).sum(), (values >= 0).sum())
    return float(min(1.0, 2 * (1 + tail) / (len(values) + 1)))


def holm(p_values):
    """Holm-adjusted p values, returned in the input order."""
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return p
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(1.0, stepped)
    return out


def permuted_weights(counts, draws=DRAWS, seed=SEED):
    """Pooled weights assigned to regions at random (draws x regions)."""
    _check_draws(draws)
    weight = np.asarray(counts, dtype=float)
    order = np.argsort(np.random.default_rng(seed).random((draws, len(weight))), axis=1)
    return (weight / weight.sum())[order]


def chance_test(gains, counts, draws=DRAWS, seed=SEED, *, weights=None):
    """Permutation tests of the shift.

    Counts are assigned to regions at random. Two-sided p values are returned
    for two statistics:

    ``p_shift_perm``
        studentized covariance of counts and gains,
        ``sum(c * e) / sqrt(sum(c**2 * e**2))`` with centered counts ``c`` and
        gains ``e``. This is the recommended test. It stays close to its nominal
        level when the spread of the gains depends on the count.
    ``p_chance``
        the shift itself, valid only if gains and counts are independent.

    ``chance_sd`` is the standard deviation of the shift over all assignments and
    ``lead_ratio`` the absolute equal-region gain divided by it. The ratio equals
    ``abs(t) / count_cv``, where ``t`` is the one-sample t statistic of the
    regional gains and ``count_cv`` the coefficient of variation of the counts
    (divisor R). ``share_changing`` is the share of assignments in which the two
    averages favor different models. ``correlation`` is the Pearson correlation
    of counts and gains, and ``critical_correlation`` is
    ``lead_ratio / sqrt(R - 1)``. The order changes exactly when the correlation
    is directed against the equal-region leader (its sign is opposite to that of
    the equal-region gain) and exceeds the critical value in size. If the critical
    value is above 1, no assignment of these counts can change the order.
    ``t`` is NaN when the gains do not vary. ``lead_ratio`` and both correlations
    are NaN when the gains or the counts do not vary.
    ``weights`` accepts the result of ``permuted_weights`` so that several pairs
    can use the same assignments.
    """
    gains, counts = _clean(gains, counts)
    w = permuted_weights(counts, draws, seed) if weights is None else weights
    r, equal, seen, sd = len(gains), gains.mean(), shift(gains, counts), chance_sd(gains, counts)
    size = np.abs(gains).max()
    varies = gains.std() > 1e-12 * size
    cv = float(counts.std() / counts.mean())
    informative = varies and cv > 1e-12
    out = {"t": float(equal / gains.std(ddof=1) * np.sqrt(r)) if varies else float("nan"), "count_cv": cv,
           "chance_sd": sd, "lead_ratio": float("nan"),
           "correlation": float("nan"), "critical_correlation": float("nan"), "share_changing": 0.0, "p_chance": 1.0, "p_shift_perm": 1.0}
    if informative:
        null = w @ gains - equal
        c, null_c, e = counts / counts.sum() - 1 / r, w - 1 / r, gains - equal
        scale, null_scale = np.sqrt(c ** 2 @ e ** 2), np.sqrt(null_c ** 2 @ e ** 2)
        stat = c @ e / scale if scale > 0 else 0.0
        null_stat = np.divide(null_c @ e, null_scale, out=np.zeros(len(w)), where=null_scale > 0)
        # The margin keeps assignments equal to the observed one despite rounding.
        out.update(lead_ratio=float(abs(equal) / sd),
                   correlation=float(c @ e / np.sqrt((c @ c) * (e @ e))),
                   critical_correlation=float(abs(equal) / sd / np.sqrt(r - 1)),
                   share_changing=float(np.mean(np.sign(null + equal) != np.sign(equal))),
                   p_chance=float((1 + (np.abs(null) >= abs(seen) - 1e-12 * size).sum()) / (len(w) + 1)),
                   p_shift_perm=float((1 + (np.abs(null_stat) >= abs(stat) * (1 - 1e-12)).sum()) / (len(w) + 1)))
    return out
