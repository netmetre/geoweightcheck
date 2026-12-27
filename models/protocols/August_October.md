# August-October 2026 test in Türkiye

English translation of the protocol dated 23 November 2026. Internal model codes are explained in brackets. The Turkish original states that the document and code were prepared before any evaluation result for the target period was seen. Observations from 1 January 2019 to 26 July 2026 had been used during earlier development.

## Hypothesis and comparison

Main hypothesis: the guarded blend developed for NO2 [H_risk_guarded] lowers the station-day weighted MAE in provinces and a period absent from training, compared with the environmental LightGBM model [A_base]. A positive A minus H difference in MAE counts as success. PM10, SO2 and O3 are separate targets. Holm-adjusted approximate bootstrap p values are reported for the four main tests.

## Time and geography

- Historical modelling: 1 January 2019 to 26 July 2026, stations with at least 90 valid days.
- Gap: 27 to 31 July 2026, not used.
- New period: 1 August to 31 October 2026, at least 75 distinct days and measurements up to at least 20 October.
- Geographic fold: GroupKFold with four groups, seed 42, held-out fold 0. Station and province blocking are two separate tests. Folds use station and province identities from the historical data only.
- Training: historical records of stations outside the held-out fold, with the 132 earlier predictors.
- Gate calibration: three inner geographic folds within the training history. Targets from the new period select no parameter.
- Same-day IDW sources: current readings of the historical training stations only. A test station, or any station in a test province, is never a source.
- Test: stations or provinces outside the historical training group, in the new period.

## Scope

The test measures same-day spatial estimation conditional on sensor readings. It does not predict a future day without measurements. The same network had indirectly contributed to method selection, so independence from the network is not claimed. The test measures generalization to records from a new period.

## Outputs

- Primary: H minus A MAE gain with province blocking, province-clustered bootstrap (95% interval) and Holm-adjusted approximate p values for four pollutants.
- Secondary: station blocking, R2, RMSE, MAE, mean bias, H against other blends [F and I], a fixed NO2 setting [K], equal-station results and distance bands of 20, 40, 80 and 160 km.
- High concentrations: recall, MAE and bias above the 90th percentile of the inner training observations.
- Sampling unit: provinces. Daily records are not treated as independent.
- The clustered bootstrap may rest on few test provinces. Sample size and uncertainty are reported.

## No changes after seeing the results

The parameter grid, high-value threshold, subgroups and period are not changed after the new observations are seen. Any later change is called a new exploratory version, and these records are then no longer an independent test.

## Later sensitivity version

After the first run, two provincial indicators were found to be incomplete for the new period. A second run held them constant. It is the version used in the main paper. The comparison of fusion with IDW and all geographic weighting were not part of this protocol.
