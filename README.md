# geoweightcheck

`geoweightcheck` asks what it means when two averages of the same validation errors rank spatial models differently. Pooled errors count every record equally, so regions with many stations dominate. Averaging errors by region first gives every region the same say. The two averages can favor different models even though the predictions are the same.

Such a reversal is easily read as a regional effect. But uneven record counts reverse close rankings even if they are assigned to regions at random. The package computes this reference, the number of reversals expected at random, and tests whether errors and record counts are related.

The package needs one table: the error of each model and the number of held-out records in each region. No model is refitted.

It reports, for every pair of models:

- the equal-region and pooled difference in error, and the shift between them, with region-resampling intervals
- whether the two averages favor different models, and at which intermediate weight the order changes
- the effective number of regions behind the pooled average
- a studentized permutation test of the shift: are gains related to record counts? A joint version covers all pairs
- the correlation of gains and counts, and the critical value it must exceed for the order to change
- the lead ratio, which is the lead relative to the chance variation of the shift. It shows which orders random counts could reverse. It is a reference, not the probability that the order holds

It also compares other weights (such as population or area), removes one region at a time, and estimates how many order changes would arise if record counts were assigned to regions at random.

## Install

Python 3.10 or later is required. The package depends on NumPy (1.24 or later) and pandas (2.0 or later). Matplotlib is needed only for figures.

Download or clone this repository, then run in its folder:

    python -m pip install ".[plot]"

No GPU or special hardware is needed. All results in the `reproduce` and `further_data` folders were computed on an ordinary CPU.

## Quick start

```python
import pandas as pd
import geoweightcheck as gw

table = pd.read_csv("examples/us_pm10_state_scores.csv", dtype={"region": str})
pairs = gw.compare_pairs(table, ["fusion", "idw"], count="n", region="region")
print(pairs[["equal", "pooled", "shift", "shift_lo", "shift_hi", "changes_order"]].round(3))
```

```
   equal  pooled  shift  shift_lo  shift_hi  changes_order
0  0.112    0.53  0.418     0.032     0.736          False
```

A positive value favors the first model. Here pooling makes the advantage of the first model almost five times as large.

The same analysis from the command line:

    geoweightcheck pairs examples/us_pm10_state_scores.csv --models fusion,idw -o pairs.csv

To start from held-out predictions instead of regional errors, use `regional_scores` or `geoweightcheck scores`.

## Limits to keep in mind

A large lead ratio is not a guarantee. In four public data sets, 2 of 99 model pairs with a ratio above 2 changed order, against 0.1 expected if counts were assigned to regions at random. In all, 29 of 189 pairs changed order, against 16 expected. Single comparisons rarely differ from chance: over all 16 comparisons of the paper, none had more changes than its 95% range under random assignment, but together there were 41 against 28 expected (one-sided p = 0.04). This excess depends on the regional unit: with counties, surveys, studies and cruises as regions of the four data sets, the total was 20 against 24. The ratio sorted pairs no better than the lead in percent, and it is a weak guide from one set of regions to another. To see whether an order changes in your own data, compare the two averages. See [further_data](further_data/README.md).

A lead of more than twice the chance variation rarely changes order only if record counts can be treated as assigned to regions at random. The ratio does not protect against two other cases: gains that are related to counts, and gains whose spread grows with the count. In simulations of the second case (81 regions, coefficient of variation of the counts 1.4, standard deviation proportional to the square root of the count, no correlation), 18% of orders changed at a ratio of 2 instead of 2%. The exact rule for the data at hand compares `correlation` with `critical_correlation`.

A test of the shift that is not significant is no guarantee either. One large region can change the order without a significant test. Repeat the comparison without the largest region (`leave_one_out`).

The test of the shift is not a new kind of test. It is related to existing tests of whether weights carry information (DuMouchel and Duncan 1983; Nevalainen et al. 2017; R packages svytest and htestClust), here applied to differences in model error between regions. See the [user guide](docs/user_guide.md).

The region-resampling interval of the shift is too narrow. In simulations without any relation between gains and counts, the nominal 95% interval excluded zero in 6-12% of samples. Use `p_shift_perm` to test the shift. At the 5% level it rejected in 4-8% of the same samples, including those in which the spread of the gains depended on the count.

The test assumes that regions are exchangeable. It rejects too often when counts and gains are both clustered in space. See the limits in the [user guide](docs/user_guide.md).

## Contents

| Folder | Content |
|---|---|
| `src/geoweightcheck` | the package |
| `docs/user_guide.md` | method, inputs, outputs, options and limits |
| `examples` | two tutorials: `us_pm10.py` (regional errors) and `from_predictions.py` (raw predictions) |
| `reproduce` | data and scripts that recompute the results of the paper |
| `further_data` | comparison with random assignment on soil, ice, soil respiration and ocean data, with protocol, scripts, tables and results |
| `models` | scripts that trained the models compared in the paper |
| `tests` | test suite |

## Reproduce the paper

    python reproduce/reproduce.py

This takes about 20 seconds. It writes the tables and the figures to `reproduce/output` and compares the values with reference results that were computed separately from the model predictions. See [reproduce/README.md](reproduce/README.md).

## Test

    python -m pip install ".[plot,test]"
    python -m pytest

## Cite and license

Please cite the software with the information in `CITATION.cff`. The code is available under the MIT license. Source measurements remain subject to the terms of their providers, listed in [reproduce/README.md](reproduce/README.md) and [further_data/README.md](further_data/README.md).
