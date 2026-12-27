"""Tutorial 1: does the choice between two models depend on the weights?

Data: mean absolute errors of two PM10 mapping methods in 48 US jurisdictions,
2025, computed from public EPA records. Regions are FIPS state codes.
"""
from pathlib import Path

import pandas as pd

import geoweightcheck as gw

here = Path(__file__).resolve().parent
table = pd.read_csv(here / "us_pm10_state_scores.csv", dtype={"region": str})
models = {"fusion": "Fusion", "idw": "IDW"}

print(gw.rank_models(table, models).round(3).to_string(index=False), "\n")

pair = gw.compare_pairs(table, models).iloc[0]
for name in ("equal", "pooled", "shift"):
    print(f"{name:>7}: {pair[name]:.3f} ({pair[name + '_lo']:.3f} to {pair[name + '_hi']:.3f})")

# Which states drive the result?
gain = table.idw - table.fusion
without = gw.leave_one_out(gain, table.n, table.region)
print("\nLowest equal-state gain after leaving out one state:")
print(without.nsmallest(3, "equal").round(3))

try:
    import matplotlib
except ImportError:
    print('\nInstall "geoweightcheck[plot]" to draw the figure.')
else:
    matplotlib.use("Agg")
    from geoweightcheck.plotting import plot_profile, plot_regions
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    plot_profile(gain, table.n, ax=ax[0])
    plot_regions(gain, table.n, table.region, ax=ax[1])
    fig.savefig(here / "us_pm10.png", dpi=150)
    print("\nFigure written to", here / "us_pm10.png")
