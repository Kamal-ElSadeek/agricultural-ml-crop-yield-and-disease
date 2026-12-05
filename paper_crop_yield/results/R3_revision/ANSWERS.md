# Paper 2 R3 - answers to the review items

generated 2026-12-03 11:14

**#7 / audit** 28242 rows, 13130 keys, 15112 extra copies (max 22 for ['India', 'Cassava', '1990']); drop_duplicates removes 2310 rows. Missing years 1990-2013: [2003]. temp.csv: years [1743, 2013], 936 country-years with >1 record in 1990-2013 (max 52), 7994 over the full span. Series gaps: 572 series jump 2002->2004; other gaps: 9.

**limitation / volatility** Wheat 1991-2010: 17.0%; Wheat 2011-2013 (test): 11.4%; Wheat 2007-2013 (rolling): 13.2%; Maize 1991-2010: 20.8%; Maize 2011-2013 (test): 12.0%; Maize 2007-2013 (rolling): 12.5%; Rice, paddy 1991-2010: 6.9%; Rice, paddy 2011-2013 (test): 6.9%; Rice, paddy 2007-2013 (rolling): 6.5%

**#8 lags** Clean arm rerun with calendar-year lags. Largest change in R2 vs the row-shift R1 run: 0.020. Models whose country-level 95% interval for the R2 gain excludes 0 (better than persistence): SVR (Rice, paddy).

**#9 cluster bootstrap** Key-level vs country-level intervals in E_report/B_clean_calendar_lags.csv (gain_lo/hi_key vs _country).

**#10 point gains** Wheat RandomForest: point +0.028 (bootstrap mean +0.029), R2 0.954 / mean of seeds 0.954; Rice, paddy TCN: point +0.026 (bootstrap mean +0.032), R2 0.945 / mean of seeds 0.938; Rice, paddy SVR: point +0.025 (bootstrap mean +0.031), R2 0.943 / mean of seeds 0.943; Wheat LSTM: point +0.022 (bootstrap mean +0.023), R2 0.948 / mean of seeds 0.946; Maize ExtraTrees: point +0.010 (bootstrap mean +0.010), R2 0.934 / mean of seeds 0.934; Maize TCN: point +0.004 (bootstrap mean +0.004), R2 0.928 / mean of seeds 0.923

**#10 stacked** Maize: gain -0.006 (seed-averaged predictions); R2 mean of seeds 0.918 vs persistence 0.924; Rice, paddy: gain -0.128 (seed-averaged predictions); R2 mean of seeds 0.785 vs persistence 0.918; Wheat: gain -0.049 (seed-averaged predictions); R2 mean of seeds 0.873 vs persistence 0.926

**#14 july table models** AdaBoost, CNN, DNN, ExtraTrees, GNN_TST, GRU, GradientBoosting, Hybrid_TCN_TFT, LSTM, RandomForest, SVR, StackedEnsemble, TCN, TST, TST_Improved, XGBoost

**#14 re-implemented (raw arm, key level)** GNN_TST Maize: R2 0.930; GNN_TST_July Maize: R2 0.925; TCN_TFT Maize: R2 0.918; GNN_TST Rice, paddy: R2 0.945; GNN_TST_July Rice, paddy: R2 0.938; TCN_TFT Rice, paddy: R2 0.929; TCN_TFT Wheat: R2 0.920; GNN_TST_July Wheat: R2 0.913; GNN_TST Wheat: R2 0.900

**tuning** Better than persistence (country-level ratio interval below 1): SVR (Rice, paddy, ratio 0.87 [0.76, 0.97]), DNN (Rice, paddy, ratio 0.90 [0.85, 0.95]), TCN (Rice, paddy, ratio 0.92 [0.82, 0.99]), SVR (Wheat, ratio 0.76 [0.61, 0.94]), DampedETS (Wheat, ratio 0.80 [0.66, 1.00]), Theta (Wheat, ratio 0.80 [0.68, 0.98]), PARC (Wheat, ratio 0.82 [0.70, 0.98]), GradientBoosting (Wheat, ratio 0.82 [0.73, 0.94]), ExtraTrees (Wheat, ratio 0.82 [0.75, 0.91]), XGBoost (Wheat, ratio 0.83 [0.74, 0.93]), DNN (Wheat, ratio 0.84 [0.75, 0.94]), RandomForest (Wheat, ratio 0.85 [0.76, 0.99]), TST (Wheat, ratio 0.87 [0.78, 0.99]), TCN_TFT (Wheat, ratio 0.87 [0.77, 0.99]), LSTM (Wheat, ratio 0.98 [0.97, 0.99]), GRU (Wheat, ratio 0.99 [0.99, 1.00])

**#11 rolling origin** Ratio < 1 with country-level interval below 1 over origins 2007-2013: tuned_XGBoost (Maize, 0.95 [0.92, 0.99]), tuned_SVR (Rice, paddy, 0.89 [0.81, 0.94]), tuned_ExtraTrees (Rice, paddy, 0.89 [0.78, 0.99]), tuned_SVR (Wheat, 0.85 [0.80, 0.92]), DampedETS (Wheat, 0.85 [0.78, 0.98]), Theta (Wheat, 0.85 [0.79, 0.95]), tuned_GradientBoosting (Wheat, 0.86 [0.81, 0.92]), tuned_ExtraTrees (Wheat, 0.87 [0.84, 0.93]), tuned_PARC (Wheat, 0.87 [0.82, 0.97]), tuned_XGBoost (Wheat, 0.87 [0.82, 0.94]), tuned_RandomForest (Wheat, 0.89 [0.84, 0.95])
