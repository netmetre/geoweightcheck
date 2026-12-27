# Reweighting the six-model province-blocked benchmark

Written 27 December 2026, before any regional score of these pairs was computed. The pooled scores of the same models were already known (historical validation table), and so were the 13 LightGBM+IDW versus IDW comparisons.

- Data: the stored out-of-fold daily predictions of IDW, ridge, random forest, XGBoost, LightGBM and LightGBM+IDW for PM10, NO2, SO2 and O3, 2019-2026. No model is refitted. The graph model is excluded because its target scaling used all stations before the split.
- Records: for each pollutant and validation design, only station-days with a valid prediction from all six models.
- Primary design: province-blocked folds. Secondary design: station-blocked folds.
- Region: province. Regional gain: difference of the two models' MAE. All 15 model pairs per pollutant, 60 per design.
- Primary outcome: number of the 60 province-blocked pairs in which the model with the lower MAE differs between equal-province (gamma 0) and pooled (gamma 1) weights. Also the lowest-error model per pollutant under each weighting.
- Secondary outcomes: the paired shift with percentile bounds from 20,000 joint province resamples (seed 42), Holm-adjusted bootstrap p values over the 60 pairs, sign changes strictly inside 0 < gamma < 1 when the endpoints agree, the effective number of provinces, and all outcomes after leaving out Istanbul.
- All 60 pairs are reported whatever the result. Pairs that share a model are dependent, so counts are descriptive.

## Addition, 27 December 2026, after the six-model results were seen

A reader could call log-scale IDW a weak interpolation baseline. We add daily ordinary kriging as a seventh method under the same province folds, before computing any of its scores. Log concentration, all reporting training stations on the day, exponential variogram with nugget fitted per fold to semivariances pooled over 300 random training days (seed 42, bins to 500 km), back-transformation exp(f)-1 as for IDW. No tuning. The 24 pairs that include kriging are reported separately from the 60 pairs above.

## Second addition, 27 December 2026, after all 84 pairs were seen

Two critical readings of the draft asked for the checks below. They are post hoc and are reported whatever the result. Written before any of them was computed, except that one reading had already given the seven-method result without Istanbul and the Holm p values for the kriging pairs.

- Chance benchmark: permute record counts across provinces within each pollutant, the same permutation for all pairs, 20,000 times. Compare the observed number of order changes and the median absolute shift with this distribution.
- Other weights: equal stations, provincial population and provincial land area. Count pairs whose order differs from the equal-province order and from the pooled order.
- Other errors: RMSE (square root of the weighted mean squared error) and MAE divided by the provincial mean concentration.
- Years: repeat the count within each calendar year.
- Kriging under station folds, so that the secondary design also has seven methods.
- Reference: the same-day mean of the training stations, on the log scale with the same back-transformation.
- All 84 pairs after leaving out each province in turn.
- Both averages of the US test after leaving out each state in turn.

Later still, an independent recalculation led to three further checks: the chance benchmark without Istanbul and without Ankara, the mean instead of the median change, and the leads of the pairs that change order in single years. The change of a lead is now defined as the difference between the two percentage leads throughout.
