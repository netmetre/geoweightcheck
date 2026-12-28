# Test of the lead ratios on four independent public data sets, and a simulation of decision rules

Written 27 December 2026 (UTC time in PROTOCOL.sha256), before any model was fitted to these data and before any score was seen.

Known at the time of writing: all results of the paper (air quality, wells, US test), including that the studentized ratio had no reversal above 2 in the single years on which it was first tried. Also known for the new data: record counts per region, the coefficient of variation C of the counts and summary statistics of the variables. The data sets were chosen for public access, open license, distance from air quality and uneven counts, not for a result. All results are reported, whatever they are. Deviations are listed in DEVIATIONS.md.

## Data

| Table | Source and license | Targets | Predictors | Primary region | Second region |
|---|---|---|---|---|---|
| soil | USDA KSSL laboratory records in the Open Soil Spectral Library v1.2, CC BY | cation exchange capacity, bulk density, water content at 1500 kPa | clay, sand, organic carbon, pH, upper and lower depth | US state | county |
| ice | Glacier Thickness Database, development version 4 on GitLab, CC BY 4.0 | ice thickness, mean of 100 m cells | elevation, relative elevation, distance to the center of the surveyed cells, log area, absolute latitude | glacier | survey |
| respiration | Global Soil Respiration Database, GitHub, MIT | annual soil respiration, unmanipulated plots | absolute latitude, mean annual temperature and precipitation, year, ecosystem and leaf habit | country | study |
| ocean | World Ocean Database bottle casts 2008-2012, NOAA open data | oxygen, phosphate, silicate, nitrate | temperature, salinity, log depth, absolute latitude, season | 10-degree square | cruise |

That is 9 targets, 9 primary and 9 second benchmarks. Not used: Pofatu rock chemistry (non-commercial license), LUCAS soils (restricted license), ISRaD (soil again), and US groundwater and geochemistry portals (not reachable from the computer used).

Fixed limits against entry errors: cation exchange capacity at most 200 cmol/kg, bulk density at most 2.65 g/cm3, water content at most 100%, nitrate at most 60, phosphate at most 5 and silicate at most 250 umol/kg. Ocean: a random third of the casts (seed 42) to limit computing time. Regions need at least 10 records. A benchmark needs at least 15 regions.

## Models and scores

Seven methods, no tuning, settings of the well-log application: linear regression, quadratic ridge regression, 50 nearest neighbors (distance weighted), random forest, extremely randomized trees, LightGBM, and XGBoost with the same number of trees, learning rate and a depth of 6. XGBoost replaces the one-predictor trend of the well logs, because close pairs are needed. Whole regions are withheld in ten folds, regions shuffled with seed 42. The second region unit has its own folds and its own fits. All methods are scored on the same records. Errors: MAE (primary) and mean squared error.

## Outcomes, for each benchmark and in total

lambda = |t|/C is the lead ratio of the paper, lambda_s the studentized ratio (denominator of S). Limits fixed now: lambda > 2, lambda_s > 2, |t| > 1.96. The lead in percent has no limit fixed in advance and enters only through the AUC.

1. Reversed pairs of 21 (equal regions against pooled) and the method with the lowest error under each average.
2. Expected reversals: sum of Phi(-lambda), and mean and 95% range over 20 000 random assignments of the counts, shared by all pairs of a benchmark (seed 42).
3. For each of the three limits: pairs above it, reversed pairs above it, reversals above it under random assignment.
4. AUC of lead in percent, |t|, lambda and lambda_s for reversed against other pairs.
5. Joint test, with threshold 0.05 and without a threshold (mean of S squared), for MAE and squared error.
6. The same after removing the region with most records.
7. Split-half check, because lambda_s uses the observed assignment and a low number of reversals above 2 follows partly from its definition: regions are divided at random into halves (200 times), the measures are computed in one half and the reversal is read in the other half.
8. Ocean only: the same predictions scored in each single year.

## What counts as success

- S1, number of reversals: in a benchmark, the observed number lies in the 95% range under random assignment. Above the range is evidence that counts and gains are related.
- S2, protection by a limit: over the primary benchmarks, at most 5% of the pairs above the limit are reversed. Judged separately for lambda, lambda_s and |t|, and also per data set.
- S3, lambda_s is better than lambda if it has a lower share of reversed pairs above 2 and at least as many pairs above 2. Otherwise it is not called better.
- S4, warning by the joint test: pairs with lambda > 2 that are reversed occur only in benchmarks with a joint p of at most 0.05 (threshold 0.05). A failure without a warning counts against the method.
- The main claim of the paper (a ratio above 2 protects against random assignment, and fails for related counts, which the joint test can show) is called strengthened if S2 holds for lambda in at least three of the four data sets and S4 has no exception. It is called weakened if S2 fails for lambda in two or more data sets.

## Simulation of decision rules

Each rule calls the order of a pair safe or not. Rules: lambda > 2, lambda_s > 2, |t| > 1.96, |t| > 3, lead above 2.5% and 5% of the mean MAE, and the same sign of both averages after removing the largest region together with the full data (leave-largest-out; this rule sees the pooled average and cannot be reversed by definition, so it is judged on the second outcome only).

Settings: 15, 50, 100 and 250 regions; lognormal counts with C of 0.5, 1, 2 and 3; correlation of gains with log counts 0, 0.1, 0.2, 0.3; spread of gains proportional to n^-0.5, n^0, n^0.5; normal gains and gains with t distribution, 4 degrees of freedom. 20 000 pairs per setting. The mean gain is normal around zero with a standard deviation of 3 standard errors, so close and clear pairs occur. The standard deviation of the gains relative to the mean MAE is log-uniform between 0.03 and 0.5.

Outcomes: (a) false reassurance, the share of pairs called safe that are reversed; (b) detection, the share of reversed pairs that are not called safe; (c) the share of all pairs called safe; (d) the share of pairs called safe whose equal-region leader has the wrong sign against the simulated true mean. Averages over settings are given separately for unrelated and related counts and for each spread.
