# Test on four further public data sets and a simulation of decision rules

Compares the number of reversals with random assignment, and tests the lead ratio, on data that were not used to develop it (Section 6 of the paper). PROTOCOL.md was written before any score existed; PROTOCOL.sha256 holds its time and checksum. DEVIATIONS.md lists departures.

Run in this folder:

    python -m pip install -r requirements.txt
    sh scripts/download.sh DOWNLOADS
    python scripts/prepare.py DOWNLOADS data_tables
    python scripts/fit.py data_tables results/scores                      # about 25 minutes on four cores
    python scripts/analyze.py results/scores results/analysis             # seconds
    python scripts/followup.py results/scores data_tables results/analysis   # seconds, post hoc checks
    python scripts/review_checks/reference_checks.py results/scores data_tables   # seconds, post hoc; saved as results/analysis/reference_checks.txt
    python scripts/simulate_rules.py results/simulation                   # about a minute
    python scripts/skill.py data_tables results/scores results/analysis/skill.csv   # MAE and R2 of the methods, post hoc
    python scripts/review_checks/matched_halves.py ..   # seconds, post hoc; saved as results/analysis/matched_halves.txt

`reproduce/figures.py` draws Fig. 5 of the paper.

`download.sh` fixes the ice data to the commit used (bf0dbfc4 of 20 November 2026, version 4.0.0-beta). The respiration data come from the current version of the repository, whose last data update was on 23 December 2026 when we downloaded it, so a later download can differ. The script compares all files with the checksums. data_tables holds the tables that were used, SHA256SUMS_downloads.txt the checksums of the downloads of 27 December 2026.

| Data | Source | Reference | License |
|---|---|---|---|
| soil | KSSL records in the Open Soil Spectral Library v1.2 | https://doi.org/10.1371/journal.pone.0296545 | CC BY 4.0 (https://doi.org/10.5281/zenodo.7599269) |
| ice | Glacier Thickness Database, version 4.0.0-beta, gitlab.com/wgms/glathida | GlaThiDa Consortium, https://doi.org/10.5904/wgms-glathida-2020-10 (version 3.1.0), and https://doi.org/10.5194/essd-12-3039-2020 | CC BY 4.0 |
| respiration | Global Soil Respiration Database, github.com/bpbond/srdb | https://doi.org/10.5194/essd-13-255-2021 | MIT |
| ocean | World Ocean Database, bottle casts 2008-2012, registry.opendata.aws/noaa-wod | https://doi.org/10.25923/z885-h264 | open NOAA data |
| state outlines | us-atlas 3.0.1 (US Census Bureau) | | ISC |

`results/scores/DATA__TARGET__REGION.csv` has one row per region: `region, fold, n, mae_*, mse_*`. `__by_year` files add the year.
`results/analysis`: `benchmarks.csv` (one row per benchmark), `pairs.csv`, `totals.csv`, `totals_by_data.csv`, and from followup.py `combined_reference.csv`, `best_method.csv`, `failures.csv`, `ratio_against_t.csv`, `calibration.csv`, `neighbor_similarity.csv`.
`best_method.csv` and the row `best_changes` compare strict minima. The paper counts methods within 0.1% as tied, which gives 3 instead of 5 changes in nine targets (`reproduce/reference_range.py`, `table_best_method.csv`).
`results/first_run` holds the scores and the analysis before the corrections 5 and 6 in DEVIATIONS.md.

The code is under the MIT license of this repository. The files in `data_tables` are extracts of the sources above and keep their licenses. We selected, filtered and averaged records as described in PROTOCOL.md, DEVIATIONS.md and `scripts/prepare.py`. The license text of the respiration data is in `data_tables/LICENSE_srdb.txt`. Please cite the sources if you use them.
