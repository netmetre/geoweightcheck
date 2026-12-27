"""Optional figures. Install with ``pip install "geoweightcheck[plot]"``."""
from __future__ import annotations

import numpy as np

from .compare import gain_profile


def _axes(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt
    return plt.subplots(figsize=(4.5, 3.4), layout="constrained")[1]


def plot_profile(gains, counts, ax=None, color="#0072B2", **kwargs):
    """Gain and its resampling bounds from equal regions to pooled records."""
    ax, p = _axes(ax), gain_profile(gains, counts, **kwargs)
    ax.axhline(0, color="#888888", lw=.8)
    ax.fill_between(p.gamma, p.lo, p.hi, color=color, alpha=.18, lw=0)
    ax.plot(p.gamma, p.gain, color=color, lw=1.8)
    ax.set_xticks([0, .5, 1], ["0\nequal regions", "0.5", "1\npooled records"])
    ax.set_ylabel("Gain of the first model")
    return ax


def plot_leads(pairs, ax=None):
    """Lead under equal regions against the pooled lead, one point per pair."""
    ax = _axes(ax)
    sign = np.where(pairs.pooled_lead_pct < 0, -1, 1)
    x, y = pairs.pooled_lead_pct * sign, pairs.equal_lead_pct * sign
    changed = pairs.changes_order.to_numpy(bool)
    ax.plot([0, x.max()], [0, x.max()], color="#888888", lw=.8, ls="--")
    ax.axhline(0, color="#888888", lw=.8)
    ax.scatter(x[~changed], y[~changed], s=18, facecolor="white", edgecolor="#0072B2", label="same order")
    ax.scatter(x[changed], y[changed], s=24, color="#C44E00", label="order changes")
    ax.set_xlabel("Pooled lead (% of error)")
    ax.set_ylabel("Same lead, equal regions (%)")
    ax.legend(frameon=False)
    return ax


def plot_regions(gains, counts, regions=None, label=3, ax=None):
    """Regional gains against record counts, with both averages as lines.

    The ``label`` regions with the most records are named when ``regions`` is given.
    """
    gains, counts, ax = np.asarray(gains, float), np.asarray(counts, float), _axes(ax)
    ax.scatter(counts, gains, s=18, facecolor="white", edgecolor="#0072B2")
    ax.axhline(0, color="#AAAAAA", lw=.7)
    ax.axhline(gains.mean(), color="#5B5B5B", ls="--", lw=1.2, label="equal regions")
    ax.axhline(np.average(gains, weights=counts), color="#C44E00", lw=1.2, label="pooled records")
    if regions is not None:
        for i in np.argsort(-counts)[:label]:
            ax.annotate(str(np.asarray(regions)[i]), (counts[i], gains[i]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Records in region")
    ax.set_ylabel("Gain of the first model")
    ax.legend(frameon=False)
    return ax
