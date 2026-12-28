# User guide

## Method

Region *r* has *n_r* held-out records on which all models are scored. Let *d_r* be the error of model B minus the error of model A in that region. A positive value favors A. The weighted gain is

    G(gamma) = sum(n_r^gamma * d_r) / sum(n_r^gamma),   0 <= gamma <= 1

With `gamma = 0` every region counts equally. With `gamma = 1` every record counts equally, which is the usual pooled error. The shift is `G(1) - G(0)`. It equals the covariance of counts and gains divided by the mean count, so it is zero when gains are unrelated to counts.

The effective number of regions is `sum(w)^2 / sum(w^2)` with `w = n^gamma`. A low value means that the average rests on a few regions.

### Chance test

If counts were assigned to regions at random, the shift would have mean zero and standard deviation

    chance_sd = sd(d) * sqrt(1 / R_eff - 1 / R)

where `sd(d)` is the sample standard deviation of the regional gains, `R` the number of regions and `R_eff` the effective number when pooling. This is exact over all assignments. `lead_ratio` is the absolute equal-region gain divided by `chance_sd`. Under a normal approximation, and only if counts are assigned to regions at random, the order changes with probability `Phi(-lead_ratio)`: about 16% for a ratio of 1 and 2% for a ratio of 2. Real counts are not assigned at random, so this is a reference and not the probability that the order changes in your data. The two averages themselves show whether an order changes. The ratio shows how that compares with random counts. In four public data sets, 2 of 99 pairs above a ratio of 2 changed order, against 0.1 expected at random (`further_data`). `chance_of_changes` gives the expected number of changes for a whole comparison and its range.

The ratio can also be written as

    lead_ratio = |t| / count_cv

where `t` is the one-sample t statistic of the regional gains and `count_cv` the coefficient of variation of the counts (divisor `R`). The more unequal the counts, the larger `t` must be before chance alone rarely changes the order. A ratio above 2 does not show that the leading model is truly better: with nearly equal counts the ratio is large even when `t` is small. Judge the lead itself from `t` or from the interval of the gain.

A ratio above 2 does not make the order safe either. If gains are related to counts, the order can change at higher ratios. In simulations with 81 regions (`reproduce/simulation_related_counts.py`), a correlation of 0.2 between the gain and the logarithm of the count, directed against the leader, changed the order in 28% of samples at a ratio of 2 instead of 2%. With a correlation of 0.5 it was 97%.

The ratio also fails without any correlation if the spread of the gains grows with the count. With 81 regions, a coefficient of variation of the counts of 1.4 and a standard deviation of the gains proportional to the square root of the count, 18% of orders changed at a ratio of 2 (`reproduce/simulation_ratio_spread.py`).

A shift that is not significant does not make the order safe. In the yearly analysis of the paper, five pairs with a ratio above 2 changed order, all with `p_shift_perm` above 0.05 (`reproduce/yearly_reversed_pairs.py`). In each of them one large province had a gain of opposite sign, and the order did not change without it. Always repeat the comparison without the largest region:

```python
gain = table["mae_b"] - table["mae_a"]
gw.leave_one_out(gain, table["n"], table["region"]).loc[table.loc[table["n"].idxmax(), "region"]]
```

### Exact rule for a change of order

Let `correlation` be the Pearson correlation of counts and gains over the regions, and

    critical_correlation = lead_ratio / sqrt(R - 1)

Pooling changes the order exactly when the correlation is directed against the equal-region leader (its sign is opposite to that of the equal-region gain) and its size exceeds `critical_correlation`. No assumption is needed. If the critical value is above 1, no assignment of these counts to the regions can change the order. For example, with 81 regions a ratio of 2 gives a critical correlation of 0.22, so a weak relation is enough.

`p_shift_perm` tests whether gains are related to record counts. It assigns the counts to regions at random 20,000 times and compares the studentized statistic

    sum(c * e) / sqrt(sum(c^2 * e^2)),   c = n - mean(n),   e = d - mean(d)

This is a permutation relative of known tests of whether weights carry information. DuMouchel and Duncan (1983) test survey weights by adding them to a regression. With a constant as the only other term, that asks whether the outcome is related to the weight, which is the question asked here with the gain as the outcome and the record count as the weight. Nevalainen et al. (2017) test whether cluster size is informative. The R packages [svytest](https://cran.r-project.org/package=svytest) and [htestClust](https://cran.r-project.org/package=htestClust) offer tests of these two kinds. `geoweightcheck` applies the idea to differences in model error between regions and does not claim a new test.

`p_chance` is the same test with the shift itself. It is only valid when gains and counts are independent. If the spread of the gains depends on the count, which is common because small regions have noisier errors, its false positive rate at the 5% level ranged from 0.2% to 47% in our simulations. `p_shift_perm` stayed between 4% and 8%.

### Joint test of all pairs

With many models, some pairs reach a small p value by chance, and pairs that share a model are dependent. `joint_shift_test` counts the pairs with `p_shift_perm` up to `alpha` and compares that number with its distribution when counts are assigned at random, with the same assignment for all pairs of a group:

```python
gw.joint_shift_test(table, models, by="pollutant")   # pairs, significant, expected, p, groups
```

It answers whether gains are related to counts anywhere in the comparison, not in which pair. Use the Holm-adjusted p values for single pairs. With the counts and errors of the air quality benchmark and random signs of the regional gains, the test rejected in 4% of data sets at the 5% level (`reproduce/joint_test_level.py`). That check does not cover spatial clustering, see "Limits".

The formulas hold for any fixed positive weights. For population or area weights, pass those weights instead of the counts, for example `gw.chance_test(gains, population)`.

## Input

One row per region (and per group, if several comparisons share a table):

| Column | Content | Default name |
|---|---|---|
| region | region name or code, unique within a group | `region` |
| count | number of held-out records, greater than zero | `n` |
| one per model | mean error of the model in the region, lower is better | none |
| group, optional | for example pollutant or year | none |

All models must be scored on the same records. Missing group, region or block names raise an exception. Missing errors do too, because dropping a region for one model would change the comparison.

Read region codes with leading zeros as text: `pd.read_csv(..., dtype={"region": str})`. The command line does this for you.

If you have predictions, one row per record, build the table with `regional_scores`:

```python
scores = gw.regional_scores(predictions, observed="y", models=["m1", "m2"], region="province", by="pollutant")
```

It keeps only records with an observation and a prediction from every model and returns `n`, `mae_<model>` and `mse_<model>`.

Choose regions that match the validation design. If whole provinces were withheld, use provinces.

## Functions

| Function | Purpose |
|---|---|
| `regional_scores` | regional MAE and MSE from predictions, on matched records |
| `rank_models` | equal-region and pooled error and rank of each model |
| `compare_pairs` | every pair of models under both averages |
| `compare_weights` | model errors under any named weights |
| `order_changes` | pairs whose order differs between two sets of errors |
| `chance_of_changes` | order changes when counts are assigned to regions at random |
| `chance_test`, `chance_sd` | permutation test and chance standard deviation of one shift |
| `joint_shift_test` | number of pairs with a significant shift against the number expected at random |
| `gain_profile` | gain and bounds between `gamma = 0` and `gamma = 1` |
| `leave_one_out` | averages after removing each region |
| `weighted_gain`, `shift`, `effective_regions`, `crossings` | single quantities |
| `bootstrap_gain`, `resample_counts`, `percentile_interval`, `bca_interval`, `bootstrap_p`, `holm` | resampling tools |

`geoweightcheck.plotting` has `plot_profile`, `plot_leads` and `plot_regions`. Each accepts a Matplotlib axis and returns it. Full descriptions are in the docstrings, for example `help(gw.compare_pairs)`.

## Output of `compare_pairs`

| Column | Meaning |
|---|---|
| `model_a`, `model_b` | the pair; positive gains favor `model_a` |
| `regions`, `records`, `effective_regions` | size of the comparison and effective number of regions when pooling |
| `equal`, `pooled`, `shift` | point estimates, each with `_lo` and `_hi` bounds |
| `equal_lead_pct`, `pooled_lead_pct` | gain as a percentage of the mean error of the two models under the same average |
| `changes_order` | the two averages favor different models |
| `crossing_gamma` | first gamma at which the order changes, empty if none |
| `resamples_disagreeing` | share of bootstrap draws in which the averages favor different models |
| `regions_favoring_a` | number of regions with a positive gain |
| `t`, `count_cv` | t statistic of the regional gains and coefficient of variation of the counts |
| `chance_sd`, `lead_ratio` | chance variation of the shift, and the equal-region lead divided by it (empty if counts or gains do not vary) |
| `correlation`, `critical_correlation` | correlation of counts and gains, and the size it must exceed, against the leader, for the order to change (see "Exact rule") |
| `share_changing` | share of random assignments of counts in which the order changes |
| `p_shift_perm`, `p_shift_perm_holm` | two-sided studentized permutation p value of the shift, and its Holm adjustment over all rows. Recommended test |
| `p_chance` | the same without studentizing, see "Chance test" |
| `p_shift`, `p_holm` | two-sided bootstrap p value of the shift, and its Holm adjustment |

## Options

- `draws` (20000) and `seed` (42) control the bootstrap. Results are identical for the same seed and row order.
- `interval="bca"` gives bias-corrected and accelerated bounds instead of percentile bounds.
- `blocks="column"` resamples blocks of regions, for example census divisions, when neighboring regions have similar gains. It cannot be combined with BCa bounds.
- `level` (0.95) sets the interval level.
- `by` separates comparisons. P values are adjusted over all groups in one call.

## Other weights and error measures

```python
# Population and area weights. "equal" is always included.
errors = gw.compare_weights(table, models, {"pooled": "n", "population": "pop", "area": "km2"})

# RMSE: pass mean squared errors and take the root after averaging.
rmse = gw.compare_weights(table, mse_models, {"pooled": "n"}, transform=np.sqrt)

# Pairs that differ in order between two weightings.
e = errors.pivot(index="model", columns="weights", values="error")
gw.order_changes(e["pooled"], e["population"])
```

`compare_pairs` averages the columns it receives. Use it with MAE or MSE, not with regional RMSE.

## Command line

    geoweightcheck scores predictions.csv --observed y --models m1,m2 --region province --by pollutant -o scores.csv
    geoweightcheck rank   scores.csv --models mae_m1=M1,mae_m2=M2 --region province --by pollutant
    geoweightcheck pairs  scores.csv --models mae_m1=M1,mae_m2=M2 --region province --by pollutant -o pairs.csv
    geoweightcheck chance scores.csv --models mae_m1=M1,mae_m2=M2 --region province --by pollutant

`column=Label` renames a model in the output. `geoweightcheck pairs --help` lists all options. The exit status is 2 if the input is not valid.

## Reading the result

- `changes_order` is true: the ranking of this pair depends on the average. State which average answers your question, or call the models tied.
- `changes_order` is false but the shift is large: both averages agree on the better model, but not on how much better it is.
- A low `effective_regions`: check `leave_one_out` before drawing conclusions from the pooled error.
- `chance_of_changes` gives an expected number of changes close to the observed one: the changes show that the models are close. They do not show that gains depend on station density.
- `lead_ratio` is above 2 and the shift is not significant: check `leave_one_out` for the largest region before calling the order stable.

## Limits

- The bootstrap interval of the shift is too narrow. In simulations without a true shift (`reproduce/simulation_unequal_spread.py`) the nominal 95% interval excluded zero in 6-12% of samples. Test the shift with `p_shift_perm`. It can still reject slightly too often (up to 8%) with few regions.
- The intervals describe sensitivity to which regions are included. Fitted models, folds and test periods are held fixed.
- The chance formula and the permutation tests treat regions as exchangeable. If counts and gains are both clustered in space, chance changes the order more often than the formula says and the test rejects too often. In our simulation (`reproduce/simulation_spatial.py`) with 81 regions and strong clustering, `p_shift_perm` was at or below 0.05 in 27% of samples without a relation, and at a lead ratio of 2 chance changed the order in 11% of samples instead of 2%. Check the similarity of neighboring regions first, for example with `reproduce/neighbor_similarity.py`. If both counts and gains are similar among neighbors, merge the regions into larger blocks (sum the counts and average the gains weighted by records) and repeat the test on the blocks. In simulations with strong clustering (`reproduce/simulation_merged_regions.py`), this lowered the false positive rate at the 5% level from 26% with 81 regions to 9% with about 24 blocks and 6% with 9 blocks. The price is power: with a true correlation of 0.5 the test found the relation in 91% of samples with 81 regions, 46% with 24 blocks and 16% with 9 blocks.
- With few regions of very unequal size the intervals can be far too narrow. In simulations for one test with 13 provinces, nominal 95% intervals covered the true shift 63% of the time (`reproduce/coverage.py`).
- Pairs that share a model are dependent, so the number of changed pairs is descriptive.
- Neither average estimates the accuracy of a map over unmonitored places. That needs weights designed for the mapped area.

## References

- DuMouchel, W. H., Duncan, G. J. (1983). Using sample survey weights in multiple regression analyses of stratified samples. Journal of the American Statistical Association 78, 535-543.
- Nevalainen, J., Oja, H., Datta, S. (2017). Tests for informative cluster size using a novel balanced bootstrap scheme. Statistics in Medicine 36, 2630-2640.
