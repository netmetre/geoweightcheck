"""Tutorial 2: start from held-out predictions of your own models.

The data are simulated. Model B is better in the few regions with many
stations and worse elsewhere, so the two averages favor different models.
"""
import numpy as np
import pandas as pd

import geoweightcheck as gw

rng = np.random.default_rng(1)
records = []
for region in range(30):
    large = region < 4
    size = 2000 if large else 100
    observed = rng.gamma(4, 5, size)
    records.append(pd.DataFrame({
        "region": f"R{region:02d}",
        "observed": observed,
        "model_a": observed + rng.normal(0, 6, size),
        "model_b": observed + rng.normal(0, 5 if large else 7, size),
    }))
predictions = pd.concat(records, ignore_index=True)

# One row per region: record count, MAE and MSE of every model on matched records.
scores = gw.regional_scores(predictions, "observed", ["model_a", "model_b"], "region")
models = {"mae_model_a": "A", "mae_model_b": "B"}
pairs = gw.compare_pairs(scores, models)
print(pairs[["model_a", "model_b", "equal", "pooled", "shift", "changes_order", "effective_regions"]].round(3).to_string(index=False))

rmse = gw.compare_weights(scores, {"mse_model_a": "A", "mse_model_b": "B"}, {"pooled": "n"}, transform=np.sqrt)
print("\nRMSE under both weightings\n", rmse.round(3).to_string(index=False))
