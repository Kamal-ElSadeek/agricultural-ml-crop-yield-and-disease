# Crop-Yield Forecasting

Predicting cereal **yield (hg/ha)** per country and year for three crops -- **Wheat, Maize, and
Rice (paddy)** -- from climate and input features. The task is framed per-crop, with the most recent
years of each country held out as the test set, so a model is scored on genuinely future years.

## Data

FAOSTAT-based tabular data joining crop yield with average rainfall, pesticide use, and average
temperature by country and year. Not included -- see [`data/README.md`](data/README.md) for the
download route. Features: `average_rain_fall_mm_per_year`, `pesticides_tonnes`, `avg_temp`, plus
country and crop identifiers and lagged yield.

## Headline result

The strongest and most stable models are **classical tree ensembles**; among the deep sequence
models, a **randomly-searched GRU (ASHA)** and a **tuned LSTM** are best. Values below are executed
test-set results from [`results/master_model_comparison.csv`](results/master_model_comparison.csv).

| Crop | Best model | R2 | RMSE (hg/ha) | MAE |
|---|---|---:|---:|---:|
| Maize | ExtraTrees | 0.966 | 5,988 | 4,333 |
| Wheat | TST + Country (deep) / GradientBoosting | 0.956 / 0.950 | 3,548 / 3,693 | 2,943 / 2,666 |
| Rice, paddy | GRU (Random + ASHA) | 0.940 | 4,485 | 3,099 |

Full per-crop, per-model ranking (17 architectures) is in the master comparison CSV.

## Models explored

Classical: RandomForest, ExtraTrees, GradientBoosting, AdaBoost, XGBoost, SVR, plus a stacked
ensemble and a DNN baseline. Deep / sequence: LSTM, GRU, TCN, a Time-Series Transformer (TST) and a
country-conditioned TST, a GNN+TST hybrid, and a Hybrid TCN-TFT. Hyperparameter search spans Optuna,
Bayesian optimization, Random search with ASHA, and a genetic algorithm. An autoencoder + XGBoost
route was tested on a larger multi-country split.

## Experiment progression

`notebooks/best_result/` holds the final and strongest notebooks:

- **`Cereal_Med_BestModels.ipynb`** -- the consolidated per-crop comparison across all classical models.
- **`Cereal_Med_GRU_random_ASHA_with_final.ipynb`** -- the best deep model (GRU, random search + ASHA).
- **`Cereal_Med_GNN_TST_Optuna_GA_FULL_Split.ipynb`** -- the GNN+TST hybrid with a GA search on a full split.
- **`Cereal_Med_RF_LSTM_PerCrop.ipynb`** -- the per-crop RF vs LSTM baseline that established tree models as the strong reference.

`notebooks/archive/` preserves the path there, roughly in order: an initial Bayesian-optimization
prototype (`V1_Cereal_BayesianOptimization`), minimal RF/LSTM trainers and an Optuna RF study, the
per-crop TCN and TST families, the tuned LSTM (`Cereal_Med_LSTM_Optuna_RunReady`), the Hybrid
TCN-TFT variants, and the autoencoder + XGBoost experiments (`Cereal_Med_AE_XGB_*`).

## Results files

- [`results/master_model_comparison.csv`](results/master_model_comparison.csv) -- every crop x model, ranked by R2.
- `results/gru_random_asha_metrics.csv`, `results/ae_xgb_grid_bayes_metrics.csv` -- per-run metric exports.
- `results/predictions/` -- per-model, per-crop test predictions used to compute the tables above.

## Reproducing

Update the data path in each notebook's config cell (originally a Colab
`/content/drive/MyDrive/...` path) to your local copy of the FAOSTAT files, then run top to bottom.
The classical-model notebooks run on CPU; the sequence models benefit from a GPU.
