# Reproduce the paper

    python -m pip install ".[plot]"
    python reproduce/reproduce.py       # tables and figures, about 20 seconds
    python reproduce/coverage.py        # simulated coverage, about a minute
    python reproduce/simulation.py reproduce/output
    python reproduce/simulation_unequal_spread.py reproduce/output/simulated_unequal_spread.csv   # about a minute on four cores
    python reproduce/simulation_spatial.py reproduce/output/simulated_spatial.csv   # a few seconds
    python reproduce/simulation_related_counts.py reproduce/output/simulated_related_counts.csv   # a second
    python reproduce/simulation_merged_regions.py reproduce/output/simulated_merged_regions.csv   # a few seconds on four cores
    python reproduce/simulation_ratio_spread.py reproduce/output/simulated_ratio_spread.csv   # a few seconds
    python reproduce/joint_test_level.py reproduce/data reproduce/output/joint_test_level.csv   # a few seconds on four cores
    python -m pip install scipy
    python reproduce/joint_test_neighbors.py reproduce/data reproduce/output   # half a minute
    python reproduce/studentized_ratio.py . reproduce/output   # studentized ratio and other choices in the joint test

Add `--no-figures` to run without Matplotlib. Results go to `reproduce/output`.

| Output | Content in the paper |
|---|---|
| `table_mae.csv` | MAE and rank of the seven methods under both averages |
| `table_all_pairs.csv` | all 84 model pairs |
| `table_order_changes.csv` | the 10 pairs that change order, with the number of complete years in which each changes |
| `table_chance.csv`, `chance_distribution.csv` | order changes when counts are assigned at random |
| `table_chance_test.csv` | observed order changes and the number expected by chance, by permutation and by formula |
| `wells_mae.csv`, `wells_pairs.csv`, `wells_chance.csv` | second application, sonic log prediction in 97 wells |
| `simulated_order_changes.csv` | simulated probability that chance changes the order |
| `neighbor_similarity_provinces.csv`, `neighbor_similarity_wells.csv` | similarity of neighboring regions (Moran's I) |
| `simulated_spatial.csv` | simulated effect of spatial correlation |
| `simulated_unequal_spread.csv` | simulated false positives and power of the tests of the shift |
| `joint_test.csv` | number of significant shifts among the 84 pairs against the number expected at random |
| `joint_test_merged.csv`, `joint_test_spatial_counts.csv` | the joint test after merging neighboring provinces into 36, 24 or 16 blocks (100 divisions each), and with random counts that are clustered in space like the observed ones |
| `yearly_calibration.csv`, `yearly_above_2.csv` | order changes in single years by lead ratio, against formula and permutation |
| `yearly_reversed_pairs.csv` | the five yearly pairs that change order at a ratio above 2, with the gain of the largest province |
| `joint_test_level.csv` | simulated false positive rate of the joint test |
| `record_caps_air.csv` | effect of limiting the number of records per province |
| `fold_effect_air.csv` | similarity of gains of provinces in the same fold |
| `formation_summary.csv`, `formation_pairs.csv` | sonic log prediction scored by formation and by group |
| `simulated_ratio_spread.csv` | simulated order changes when the spread of the gains depends on the count |
| `simulated_related_counts.csv` | simulated order changes when counts and gains are related |
| `simulated_merged_regions.csv` | simulated effect of merging neighboring regions |
| `table_checks.csv`, `errors_by_weight.csv` | other weights, error measures, years and designs |
| `leave_one_province_out.csv` | order changes and best methods after leaving out each province |
| `table_additional_tests.csv` | the 13 comparisons of LightGBM+IDW (fusion) with IDW |
| `us_leave_one_state_out.csv`, `us_division_bootstrap.csv` | sensitivity of the US test |
| `table_coverage.csv` | simulated coverage of the shift intervals |
| `table_reference_range.csv` | observed order changes in 16 comparisons, with mean and 95% range under random assignment (Fig. 5a), for MAE and squared error |
| `table_reference_total.csv` | the 16 comparisons taken together, subsets of them, and the total with other regional units, against random assignment |
| `table_best_method.csv` | targets whose best method changes with the average, against random assignment (methods within 0.1% are tied) |
| `table_further_data.csv` | pairs, reversed pairs and pairs above three limits in the four further data sets |
| `Fig1.pdf`, `Fig3.pdf`, `Fig4.pdf`, `Fig5.pdf`, `FigS1.pdf` | figures of the same number. Fig. S1 is in Supplementary File 1 |
| `Fig2_records_per_province.pdf` | records per province. The station maps of Fig. 2 need the station data |
| `studentized_ratio*.csv`, `joint_test_choices.csv` | studentized lead ratio, and the joint test with other thresholds, error measures and years |
| `verification.csv` | comparison with `reproduce/expected` |

The files in `expected` come from the original analysis scripts, which started from the model predictions and did not use this package. The checks added in version 0.3.0 use its function `chance_sd`. All values agree to 1e-6 or better, with two exceptions. The scores by formation and by group are stored in single precision, and the comparison allows a difference of 1e-5. The census-division interval was drawn from another random stream.

`v3_checks.py` is run by `reproduce.py`. `formations.py` needs the errors of single samples, which `models/wells/formations_fit.py` writes. `reproduce.py` repeats its first fold division from the stored scores. `record_caps_wells.csv`, `fold_effect_wells.csv` and the other fold divisions in `formation_summary.csv` can only be recomputed with the refitted models.

The test on four further public data sets and the simulation of the limits have their own folder, [further_data](../further_data/README.md), with protocol, scripts, tables and results. `reproduce.py` runs `further_data.py`, which counts the pairs again with the functions of this package, and `reference_range.py`, which compares the number of order changes with random assignment.

## Data

| File | Content |
|---|---|
| `region_scores_full.csv` | per province and pollutant: station-days `n`, stations, mean observed value, and for each method `mae_`, `mse_` and `station_mean_mae_` (MAE per station, averaged over stations). Folds withheld whole provinces |
| `station_fold_region_mae.csv` | MAE by province when stations were withheld |
| `region_mae_by_year.csv` | MAE by province and year. 2026 ends on 26 July |
| `region_pairs.csv` | gain of fusion over IDW in each region of the 13 additional tests |
| `well_scores.csv` | samples `n`, MAE and MSE (sonic log, microseconds per foot) of seven methods in each of 97 withheld wells |
| `formation_scores.csv`, `group_scores.csv` | the same errors by formation (at least 100 samples from 3 wells) and by lithostratigraphic group, with the number of wells |
| `province_folds.csv` | validation fold of each province |
| `province_coordinates.csv` | mean position of the stations in each province, km in a projected system. For a province with one station this is the position of that station |
| `well_coordinates.csv` | position of each well, m in a projected system |
| `province_population_area.csv` | population in 2025, density, and area derived from the two |

Air quality concentrations and MAE are in micrograms per cubic meter. Method codes in the air quality files are `idw`, `kriging`, `ridge`, `rf` (random forest), `xgb`, `lgbm` and `lgbm_idw` (fusion). Pollutants are PM10, NO2, SO2 and O3.

Station measurements are not included. The Turkish measurements are available from the [National Air Quality Monitoring Network](https://sim.csb.gov.tr/STN/STN_Report/StationDataDownloadNew) of the Ministry of Environment, Urbanisation and Climate Change, and the US measurements from [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html). Population and density come from the Turkish Statistical Institute.

The well scores were computed from the training file of the FORCE 2020 machine learning competition (Bormann et al. 2020, [doi:10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156)), licensed CC BY 4.0. The well positions come from the same file. The logs themselves are not included. `models/README.md` explains how to refit the models.
