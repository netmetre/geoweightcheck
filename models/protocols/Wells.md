# Second application: sonic log prediction in Norwegian wells

Written 27 December 2026, before any model was fitted to these data and before any score was seen. The air quality results were known. The aim is to see whether the weighting check behaves in the same way in a different geoscience problem with public data. The result is reported whatever it is.

- Data: training file of the FORCE 2020 machine learning competition (Bormann et al. 2020, CC BY 4.0), 98 wells on the Norwegian shelf.
- Target: compressional sonic log DTC (microseconds per foot).
- Predictors: true vertical depth (minus Z_LOC), gamma ray GR, bulk density RHOB, neutron porosity NPHI and log10 of deep resistivity RDEP. No well name or location.
- Records: samples with all six values present and RDEP above zero, every fifth sample of each well in depth order, wells with at least 100 such samples.
- Validation: whole wells withheld, ten folds, wells shuffled with seed 42.
- Seven methods, no tuning: (1) linear depth trend, (2) linear regression, (3) ridge regression with quadratic terms (penalty 1, standardized), (4) 50 nearest neighbors on standardized predictors, distance weighted, (5) random forest with 200 trees and at least 20 samples per leaf, (6) extremely randomized trees with the same settings, (7) LightGBM with 500 trees, learning rate 0.05, 31 leaves and at least 100 samples per leaf. Defaults otherwise. Seed 42.
- Error: MAE. Region: well. Weights: equal wells and pooled samples.
- Outcomes: the best method under each average, the number of the 21 pairs that change order, the median change of the lead, the chance benchmark (20,000 random assignments of sample counts to wells), well-resampling intervals (20,000 draws, seed 42) with Holm adjustment, and results with RMSE.
