# Model training scripts

These scripts produced the predictions that the paper compares. The weighting analysis does not need them: it starts from the regional scores in `reproduce/data`. The model code is unchanged from the recorded runs. Comments and messages were translated into English, a local default path was removed and some folders were renamed, so file checksums differ from the recorded ones. The scripts are separate from the `geoweightcheck` package.

    python -m pip install -r models/requirements.txt

## United States test: can be refitted from public data

Download `daily_81102_2022.zip` to `daily_81102_2025.zip` from the daily particulate matter table on [EPA AirData](https://aqs.epa.gov/aqsweb/airdata/download_files.html), leave them compressed, and run

    python models/residual/aqs.py FOLDER_WITH_ZIPS OUTPUT_FOLDER

`residual/AQS_summary_expected.json` holds the published result and the checksums of the files that were used. EPA updates these files, so new downloads can give slightly different values. `OUTPUT_FOLDER/AQS_state_scores.csv` can be passed to the package:

    geoweightcheck pairs OUTPUT_FOLDER/AQS_state_scores.csv --region il --models fusion,idw

## Well logs: can be refitted from public data

Download [train.zip](https://raw.githubusercontent.com/bolgebrygg/Force-2020-Machine-Learning-competition/master/lithology_competition/data/train.zip) of the FORCE 2020 competition ([doi:10.5281/zenodo.4351156](https://doi.org/10.5281/zenodo.4351156), CC BY 4.0, 92 MB), extract `train.csv` and run

    python models/wells/well_logs.py train.csv well_scores.csv

This takes about five minutes on a CPU. The result can be compared with `reproduce/data/well_scores.csv`. `protocols/Wells.md` holds the rules written before the models were fitted.

The analysis by formation and with other fold divisions needs the errors of single samples (about 25 minutes on four cores):

    python models/wells/formations_fit.py train.csv errors
    python reproduce/formations.py errors OUTPUT_FOLDER

`OUTPUT_FOLDER` must exist. The rules are in `protocols/Formations.md`.

## Turkish models: need the station panel

The panel joins the measurements with 132 predictors and is not included, so these scripts cannot be run from this repository alone. They document the settings of every model.

| Script | Content |
|---|---|
| `turkey/cbs_modelleme_original.py` | benchmark: IDW, ridge, random forest, XGBoost, LightGBM, LightGBM+IDW and a graph network that the paper does not compare |
| `turkey/daily_kriging.py` | daily ordinary kriging under the same folds |
| `turkey/benchmark_checks.py`, `turkey/export_region_tables.py` | regional scores from the predictions |
| `turkey/temporal_holdout_v9.py` with `transfer_v8_frozen.py`, `risk_gate_v7_frozen.py`, `analyze_v9.py` | August-October 2026 test |
| `turkey/ozellikler.json` | names of the 132 predictors |
| `seasonal/seasonal.py` | four-season test |
| `residual/residual.py`, `residual/aggregation.py` | January-July 2026 test |
| `protocols` | rules written for each analysis |

The benchmark ran with Python 3.11 and the later tests with Python 3.12. The graph network used a GPU if one was available.

## Glossary

Column names and some identifiers are Turkish because they match the stored data.

| Turkish | English |
|---|---|
| `istasyon`, `istasyon_id` | station, station code |
| `il` | province (US state in `aqs.py`) |
| `tarih`, `yil`, `yilin_gunu` | date, year, day of year |
| `gozlem`, `tahmin` | observation, prediction |
| `kat`, `sema` | fold, validation scheme |
| `kirletici`, `hedef` | pollutant, target |
| `ozellik`, `eksik` | predictor, missing |
| `komsu`, `en_yakin` | neighbor, nearest |
| `egitim`, `agirlik` | training, weight |
| `rastgele`, `hizli` | random, quick |
| `kayit`, `durum`, `metrik` | log, status, metric |
| `nufus`, `yogunluk`, `yapilasma_oran` | population, density, built-up share |
