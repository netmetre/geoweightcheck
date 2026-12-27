"""Weighted averages of regional errors and the quantities derived from them."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(values, counts):
    values = np.asarray(values, dtype=float)
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 1 or values.shape[:1] != counts.shape:
        raise ValueError("values and counts must have one entry per region")
    if len(counts) < 2:
        raise ValueError("at least two regions are needed")
    if not np.isfinite(values).all():
        raise ValueError("regional values must be finite; score all models on the same regions")
    if not (np.isfinite(counts).all() and (counts > 0).all()):
        raise ValueError("counts must be positive and finite")
    return values, counts


def _labels(models):
    """Map of column to label; two models must not share a label."""
    labels = dict(models) if isinstance(models, dict) else {m: m for m in models}
    if len(set(labels.values())) < len(labels):
        raise ValueError("model labels must be unique")
    return labels


def _total(counts):
    """Sum of the counts, as an integer if it is a whole number."""
    total = float(np.sum(counts))
    return int(total) if total.is_integer() else total


def weighted_gain(gains, counts, gamma=1.0):
    """Average regional gain with weights ``counts ** gamma``.

    ``gamma=0`` gives every region the same weight and ``gamma=1`` gives every
    record the same weight. An array of gammas returns an array.
    """
    gains, counts = _clean(gains, counts)
    g = np.atleast_1d(np.asarray(gamma, dtype=float))
    # Scaling by the largest count leaves the average unchanged and avoids overflow.
    w = (counts / counts.max())[:, None] ** g
    out = (w * gains[:, None]).sum(0) / w.sum(0)
    return float(out[0]) if np.ndim(gamma) == 0 else out


def shift(gains, counts):
    """Pooled minus equal-region gain.

    Equal to the covariance of counts and gains divided by the mean count.
    """
    gains, counts = _clean(gains, counts)
    return float(np.mean((counts - counts.mean()) * (gains - gains.mean())) / counts.mean())


def effective_regions(counts, gamma=1.0):
    """Effective number of regions, ``(sum w)**2 / sum w**2`` with ``w = counts**gamma``."""
    counts = np.asarray(counts, dtype=float)
    _clean(np.zeros(len(counts)), counts)
    w = (counts / counts.max()) ** gamma
    return float(w.sum() ** 2 / (w @ w))


def chance_sd(gains, counts):
    """Standard deviation of the shift when counts are assigned to regions at random.

    Exact over all assignments: ``std(gains, ddof=1) * sqrt(1/R_eff - 1/R)``.
    Any fixed positive weights, such as population, can take the place of the counts.
    """
    gains, counts = _clean(gains, counts)
    spread = max(1 / effective_regions(counts) - 1 / len(counts), 0.0)
    return float(gains.std(ddof=1) * np.sqrt(spread))


def crossings(gains, counts, points=1001):
    """Values of gamma in [0, 1] at which the weighted gain changes sign.

    The profile is evaluated on a regular grid and each sign change is refined
    by linear interpolation. An empty array means that one model leads throughout.
    """
    grid = np.linspace(0, 1, points)
    g = weighted_gain(gains, counts, grid)
    i = np.flatnonzero(np.sign(g[:-1]) * np.sign(g[1:]) < 0)
    found = grid[i] - g[i] * (grid[i + 1] - grid[i]) / (g[i + 1] - g[i])
    return np.unique(np.r_[found, grid[g == 0]])


def leave_one_out(gains, counts, regions=None):
    """Equal, pooled and shift values after removing each region in turn."""
    gains, counts = _clean(gains, counts)
    if len(gains) < 3:
        raise ValueError("leave-one-out needs at least three regions")
    equal = (gains.sum() - gains) / (len(gains) - 1)
    pooled = (gains @ counts - gains * counts) / (counts.sum() - counts)
    index = pd.Index(range(len(gains)) if regions is None else regions, name="removed_region")
    return pd.DataFrame({"equal": equal, "pooled": pooled, "shift": pooled - equal}, index=index)


def regional_scores(predictions, observed, models, region, by=None):
    """Aggregate held-out predictions to regional errors on matched records.

    Parameters
    ----------
    predictions : DataFrame with one row per held-out record.
    observed, region : names of the observation and region columns.
    models : list of prediction columns, or a dict mapping column to label.
    by : optional column name(s) defining separate comparisons, e.g. a pollutant.

    Returns
    -------
    DataFrame with ``n``, ``mae_<model>`` and ``mse_<model>`` for each region.
    Only records with an observation and a prediction from every model are used,
    so all models are scored on the same records.
    """
    labels = _labels(models)
    by = [by] if isinstance(by, str) else list(by or [])
    keys = by + [region]
    missing = set(keys + [observed, *labels]) - set(predictions.columns)
    if missing:
        raise KeyError(f"columns not found: {sorted(missing)}")
    if predictions[keys].isna().any().any():
        raise ValueError("region and grouping columns must not contain missing values")
    values = predictions[[observed, *labels]].astype(float)
    ok = np.isfinite(values).all(axis=1)
    error = values.loc[ok, list(labels)].sub(values.loc[ok, observed], axis=0)
    frame = predictions.loc[ok, keys].copy()
    for column, label in labels.items():
        frame[f"mae_{label}"] = error[column].abs()
        frame[f"mse_{label}"] = error[column] ** 2
    grouped = frame.groupby(keys, sort=False, observed=True)
    out = grouped.mean()
    out.insert(0, "n", grouped.size())
    return out.reset_index()
