# Paper 1 R4 - do other tuning methods beat persistence?

generated 2026-12-11 23:52

Ratio = RMSE / RMSE of the reference on the test keys 2011-2013; below 1 is better. 'both' = the country-year and the country
bootstrap intervals both lie below 1. DT = damped trend (uses only the yield series).

## Wheat

damped trend vs persistence: 0.796 [0.66, 1.00]

Test ratio to persistence (* = both intervals below 1):

| model            | Grid   | Random   | TPE    | GP-BO   | Hyperband   | GA     | PSO    | DE     | CMA-ES   |
|:-----------------|:-------|:---------|:-------|:--------|:------------|:-------|:-------|:-------|:---------|
| ExtraTrees       | 0.786  | 0.781*   | 0.792* | 0.891   | 0.781*      | 0.855* | 0.787  | 0.791  | 0.773*   |
| GradientBoosting | 0.836* | 0.838*   | 0.82*  | 0.847*  | 0.838*      | 0.816* | 0.838* | 1.055  | 1.131    |
| LightGBM         | 0.847* | 0.821*   | 0.956  | 0.801   | 0.821*      | 0.94   | 0.786  | 0.878* | 0.897    |
| PARC             | 0.879* | 1.01     | 0.819* | 0.794*  | 1.01        | 0.932  | 0.954  | 0.918  | 0.803*   |
| RandomForest     | 0.852* | 0.854*   | 0.853  | 0.871   | 0.854*      | 0.816* | 0.901  | 1.074  | 0.835*   |
| SVR              | 0.777  | 0.788    | 0.755* | 0.779   | 0.788       | 0.785* | 0.812* | 0.775* | 0.803*   |
| XGBoost          | 0.846* | 0.984    | 0.827* | 0.844   | 0.984       | 0.824  | 0.828* | 0.889  | 0.82*    |

- combinations that beat persistence (both intervals): 34 of 63
- combinations that beat damped trend (both intervals): 0 of 63

Selected best per method (lowest inner ratio across models):

| method    | model            |   inner |   ratio |   lo_key |   hi_key |   lo_country |   hi_country | beats_persistence   |   ratio_vs_DT | beats_DT   |
|:----------|:-----------------|--------:|--------:|---------:|---------:|-------------:|-------------:|:--------------------|--------------:|:-----------|
| Grid      | SVR              |   0.887 |   0.777 |    0.616 |    1.016 |        0.61  |        1.003 | False               |         0.976 | False      |
| Random    | XGBoost          |   0.884 |   0.984 |    0.883 |    1.173 |        0.899 |        1.163 | False               |         1.236 | False      |
| TPE       | LightGBM         |   0.829 |   0.956 |    0.828 |    1.192 |        0.843 |        1.16  | False               |         1.201 | False      |
| GP-BO     | PARC             |   0.869 |   0.794 |    0.681 |    0.96  |        0.723 |        0.919 | True                |         0.998 | False      |
| Hyperband | XGBoost          |   0.884 |   0.984 |    0.883 |    1.173 |        0.899 |        1.163 | False               |         1.236 | False      |
| GA        | GradientBoosting |   0.848 |   0.816 |    0.719 |    0.971 |        0.72  |        0.936 | True                |         1.025 | False      |
| PSO       | PARC             |   0.841 |   0.954 |    0.869 |    1.117 |        0.903 |        1.037 | False               |         1.199 | False      |
| DE        | GradientBoosting |   0.866 |   1.055 |    0.934 |    1.301 |        0.944 |        1.313 | False               |         1.325 | False      |
| CMA-ES    | GradientBoosting |   0.88  |   1.131 |    0.917 |    1.537 |        0.949 |        1.536 | False               |         1.42  | False      |

- **overall selected best** (lowest inner ratio of all): TPE LightGBM, test ratio 0.956 [0.83, 1.19] / [0.84, 1.16] -> beats persistence: False; vs damped trend 1.201, beats DT: False
- oracle best (chosen on the test set, optimistic): TPE SVR, test ratio 0.755 [0.61, 0.95] / [0.61, 0.94]

R3 reference (same models):

source            R3 TPE + median pruning  R3 untuned (defaults)
model                                                           
ExtraTrees                          0.821                  0.945
GradientBoosting                    0.820                  0.928
LightGBM                            0.956                    NaN
PARC                                0.819                    NaN
RandomForest                        0.853                  0.789
SVR                                 0.755                  0.856
XGBoost                             0.827                  0.847

## Maize

damped trend vs persistence: 0.973 [0.85, 1.07]

Test ratio to persistence (* = both intervals below 1):

| model            |   Grid |   Random |   TPE |   GP-BO |   Hyperband |    GA |   PSO |    DE |   CMA-ES |
|:-----------------|-------:|---------:|------:|--------:|------------:|------:|------:|------:|---------:|
| ExtraTrees       |  1.139 |    0.995 | 1.08  |   1.104 |       0.995 | 1.017 | 1.117 | 0.994 |    1.035 |
| GradientBoosting |  1.123 |    1.02  | 1.052 |   1.02  |       1.02  | 0.985 | 1.067 | 1.083 |    1.276 |
| LightGBM         |  1.162 |    1.038 | 1.053 |   0.971 |       1.038 | 1.124 | 1.336 | 1.077 |    1.153 |
| PARC             |  1.052 |    1.044 | 1.016 |   1.282 |       1.044 | 1.01  | 1.183 | 1.093 |    1.092 |
| RandomForest     |  1.197 |    1.005 | 1.194 |   1.159 |       1.005 | 1.027 | 1.163 | 1.024 |    1.016 |
| SVR              |  1.08  |    1.038 | 0.985 |   1.067 |       1.029 | 1.033 | 1.092 | 1.064 |    1.017 |
| XGBoost          |  1.105 |    1.319 | 0.987 |   1.067 |       1.319 | 0.991 | 0.988 | 0.965 |    1.227 |

- combinations that beat persistence (both intervals): 0 of 63
- combinations that beat damped trend (both intervals): 0 of 63

Selected best per method (lowest inner ratio across models):

| method    | model            |   inner |   ratio |   lo_key |   hi_key |   lo_country |   hi_country | beats_persistence   |   ratio_vs_DT | beats_DT   |
|:----------|:-----------------|--------:|--------:|---------:|---------:|-------------:|-------------:|:--------------------|--------------:|:-----------|
| Grid      | GradientBoosting |   0.777 |   1.123 |    0.937 |    1.322 |        0.997 |        1.267 | False               |         1.154 | False      |
| Random    | GradientBoosting |   0.806 |   1.02  |    0.861 |    1.164 |        0.925 |        1.141 | False               |         1.049 | False      |
| TPE       | GradientBoosting |   0.688 |   1.052 |    0.823 |    1.276 |        0.882 |        1.237 | False               |         1.082 | False      |
| GP-BO     | GradientBoosting |   0.755 |   1.02  |    0.825 |    1.221 |        0.873 |        1.164 | False               |         1.049 | False      |
| Hyperband | SVR              |   0.797 |   1.029 |    0.87  |    1.19  |        0.92  |        1.141 | False               |         1.057 | False      |
| GA        | LightGBM         |   0.789 |   1.124 |    0.832 |    1.415 |        0.864 |        1.34  | False               |         1.156 | False      |
| PSO       | PARC             |   0.767 |   1.183 |    0.945 |    1.443 |        1.042 |        1.343 | False               |         1.216 | False      |
| DE        | GradientBoosting |   0.819 |   1.083 |    0.943 |    1.24  |        0.999 |        1.199 | False               |         1.114 | False      |
| CMA-ES    | GradientBoosting |   0.714 |   1.276 |    0.994 |    1.57  |        1.109 |        1.451 | False               |         1.311 | False      |

- **overall selected best** (lowest inner ratio of all): TPE GradientBoosting, test ratio 1.052 [0.82, 1.28] / [0.88, 1.24] -> beats persistence: False; vs damped trend 1.082, beats DT: False
- oracle best (chosen on the test set, optimistic): DE XGBoost, test ratio 0.965 [0.93, 1.00] / [0.95, 0.99]

R3 reference (same models):

source            R3 TPE + median pruning  R3 untuned (defaults)
model                                                           
ExtraTrees                          1.080                  0.934
GradientBoosting                    1.052                  1.146
LightGBM                            1.053                    NaN
PARC                                1.016                    NaN
RandomForest                        1.194                  1.113
SVR                                 0.985                  1.035
XGBoost                             0.987                  1.130

## Rice, paddy

damped trend vs persistence: 0.949 [0.77, 1.07]

Test ratio to persistence (* = both intervals below 1):

| model            | Grid   |   Random | TPE    | GP-BO   | Hyperband   | GA     | PSO    | DE     | CMA-ES   |
|:-----------------|:-------|---------:|:-------|:--------|:------------|:-------|:-------|:-------|:---------|
| ExtraTrees       | 0.835* |    0.85  | 0.859  | 0.842   | 0.85        | 0.839  | 0.873  | 0.835  | 0.856*   |
| GradientBoosting | 0.752* |    0.927 | 1.031  | 1.037   | 0.927       | 0.989  | 0.916  | 0.856* | 0.992    |
| LightGBM         | 0.839* |    1.028 | 0.872  | 0.941   | 0.797       | 0.833  | 0.945  | 1.011  | 0.952    |
| PARC             | 0.794* |    0.968 | 1.003  | 0.896*  | 0.885*      | 0.799* | 0.897* | 0.898* | 0.827*   |
| RandomForest     | 0.883* |    0.904 | 0.861  | 0.854   | 0.904       | 0.861  | 0.855  | 0.867* | 0.866*   |
| SVR              | 0.977  |    0.893 | 0.867* | 0.871*  | 0.926       | 0.902* | 0.857* | 0.92   | 0.827    |
| XGBoost          | 0.827* |    0.947 | 1.024  | 0.979   | 0.947       | 0.998  | 1.013  | 0.959  | 0.93     |

- combinations that beat persistence (both intervals): 20 of 63
- combinations that beat damped trend (both intervals): 0 of 63

Selected best per method (lowest inner ratio across models):

| method    | model      |   inner |   ratio |   lo_key |   hi_key |   lo_country |   hi_country | beats_persistence   |   ratio_vs_DT | beats_DT   |
|:----------|:-----------|--------:|--------:|---------:|---------:|-------------:|-------------:|:--------------------|--------------:|:-----------|
| Grid      | SVR        |   0.846 |   0.977 |    0.649 |    1.177 |        0.667 |        1.285 | False               |         1.029 | False      |
| Random    | ExtraTrees |   0.841 |   0.85  |    0.676 |    1     |        0.715 |        1.044 | False               |         0.896 | False      |
| TPE       | XGBoost    |   0.806 |   1.024 |    0.751 |    1.151 |        0.814 |        1.137 | False               |         1.08  | False      |
| GP-BO     | ExtraTrees |   0.818 |   0.842 |    0.71  |    1.004 |        0.721 |        1.069 | False               |         0.888 | False      |
| Hyperband | ExtraTrees |   0.841 |   0.85  |    0.676 |    1     |        0.715 |        1.044 | False               |         0.896 | False      |
| GA        | XGBoost    |   0.874 |   0.998 |    0.735 |    1.126 |        0.828 |        1.102 | False               |         1.052 | False      |
| PSO       | ExtraTrees |   0.83  |   0.873 |    0.718 |    1.089 |        0.736 |        1.16  | False               |         0.92  | False      |
| DE        | ExtraTrees |   0.859 |   0.835 |    0.621 |    1.165 |        0.715 |        1.091 | False               |         0.88  | False      |
| CMA-ES    | XGBoost    |   0.802 |   0.93  |    0.653 |    1.314 |        0.737 |        1.348 | False               |         0.98  | False      |

- **overall selected best** (lowest inner ratio of all): CMA-ES XGBoost, test ratio 0.930 [0.65, 1.31] / [0.74, 1.35] -> beats persistence: False; vs damped trend 0.980, beats DT: False
- oracle best (chosen on the test set, optimistic): Grid GradientBoosting, test ratio 0.752 [0.56, 0.91] / [0.60, 0.96]

R3 reference (same models):

source            R3 TPE + median pruning  R3 untuned (defaults)
model                                                           
ExtraTrees                          0.859                  0.841
GradientBoosting                    1.031                  0.885
LightGBM                            0.872                    NaN
PARC                                1.003                    NaN
RandomForest                        0.861                  0.890
SVR                                 0.867                  0.833
XGBoost                             1.024                  0.909

## Rolling origin 2007-2013 (selected best of each method)

**Maize, all origins:** Hyperband:SVR 0.89; GP-BO:GradientBoosting 0.94; Grid:GradientBoosting 0.94; Random:GradientBoosting 0.94; DE:GradientBoosting 0.96; TPE:GradientBoosting 0.97; PSO:PARC 0.99; Persistence 1.00; CMA-ES:GradientBoosting 1.01; Theta 1.03; DampedETS 1.04; GA:LightGBM 1.04

**Maize, not used in tuning (2007, 2011-13):** Hyperband:SVR 0.96; Persistence 1.00; Random:GradientBoosting 1.03; DE:GradientBoosting 1.05; GP-BO:GradientBoosting 1.07; Theta 1.07; Grid:GradientBoosting 1.08; PSO:PARC 1.14; DampedETS 1.15; CMA-ES:GradientBoosting 1.16; TPE:GradientBoosting 1.17; GA:LightGBM 1.22

**Rice, paddy, all origins:** GP-BO:ExtraTrees 0.88*; Random:ExtraTrees 0.89; Hyperband:ExtraTrees 0.89; PSO:ExtraTrees 0.90; DE:ExtraTrees 0.92; Grid:SVR 0.92; CMA-ES:XGBoost 0.92; TPE:XGBoost 0.94; GA:XGBoost 0.96; Theta 0.96; DampedETS 0.97; Persistence 1.00

**Rice, paddy, not used in tuning (2007, 2011-13):** GP-BO:ExtraTrees 0.90; Random:ExtraTrees 0.91; Hyperband:ExtraTrees 0.91; PSO:ExtraTrees 0.93; DE:ExtraTrees 0.94; Grid:SVR 0.95; CMA-ES:XGBoost 0.99; TPE:XGBoost 0.99; Theta 0.99; GA:XGBoost 0.99; Persistence 1.00; DampedETS 1.01

**Wheat, all origins:** DampedETS 0.85*; Theta 0.85*; GP-BO:PARC 0.86*; GA:GradientBoosting 0.86*; Grid:SVR 0.89; TPE:LightGBM 0.92; PSO:PARC 0.92; Hyperband:XGBoost 0.95; Random:XGBoost 0.95; DE:GradientBoosting 0.97; CMA-ES:GradientBoosting 1.00; Persistence 1.00

**Wheat, not used in tuning (2007, 2011-13):** DampedETS 0.83; Theta 0.83; GP-BO:PARC 0.84*; GA:GradientBoosting 0.87*; Grid:SVR 0.88; TPE:LightGBM 0.96; PSO:PARC 0.97; Hyperband:XGBoost 0.99; Random:XGBoost 0.99; Persistence 1.00; DE:GradientBoosting 1.02; CMA-ES:GradientBoosting 1.06

## Long budget: best configuration after k evaluations (inner ratio -> test ratio to persistence; * = both intervals below 1)

**Maize, CMA-ES (GradientBoosting):** k=30: 0.872 -> 1.061 (vs DT 1.091); k=60: 0.714 -> 1.276 (vs DT 1.311); k=100: 0.714 -> 1.276 (vs DT 1.311); k=150: 0.656 -> 1.180 (vs DT 1.213); k=200: 0.656 -> 1.180 (vs DT 1.213); k=300: 0.643 -> 1.207 (vs DT 1.240)

**Maize, DE (GradientBoosting):** k=30: 0.926 -> 1.003 (vs DT 1.031); k=60: 0.819 -> 1.083 (vs DT 1.114); k=100: 0.807 -> 1.084 (vs DT 1.114); k=150: 0.775 -> 1.101 (vs DT 1.131); k=200: 0.775 -> 1.101 (vs DT 1.131); k=300: 0.736 -> 1.280 (vs DT 1.315)

**Maize, GP-BO (GradientBoosting):** k=30: 0.781 -> 1.014 (vs DT 1.042); k=60: 0.755 -> 1.020 (vs DT 1.049); k=100: 0.590 -> 1.139 (vs DT 1.171); k=150: 0.563 -> 1.147 (vs DT 1.179); k=200: 0.563 -> 1.134 (vs DT 1.166); k=300: 0.563 -> 1.138 (vs DT 1.170)

**Maize, TPE (GradientBoosting):** k=30: 0.712 -> 1.233 (vs DT 1.267); k=60: 0.688 -> 1.052 (vs DT 1.082); k=100: 0.688 -> 1.052 (vs DT 1.082); k=150: 0.674 -> 1.070 (vs DT 1.100); k=200: 0.653 -> 1.146 (vs DT 1.178); k=300: 0.604 -> 1.173 (vs DT 1.206)

**Rice, paddy, CMA-ES (XGBoost):** k=30: 0.826 -> 0.993 (vs DT 1.047); k=60: 0.802 -> 0.930 (vs DT 0.980); k=100: 0.802 -> 0.930 (vs DT 0.980); k=150: 0.802 -> 0.930 (vs DT 0.980); k=200: 0.802 -> 0.930 (vs DT 0.980); k=300: 0.802 -> 0.930 (vs DT 0.980)

**Rice, paddy, DE (XGBoost):** k=30: 0.859 -> 0.959 (vs DT 1.010); k=60: 0.859 -> 0.959 (vs DT 1.010); k=100: 0.859 -> 0.959 (vs DT 1.010); k=150: 0.856 -> 0.903 (vs DT 0.951); k=200: 0.775 -> 0.955 (vs DT 1.006); k=300: 0.775 -> 0.955 (vs DT 1.006)

**Rice, paddy, GP-BO (XGBoost):** k=30: 0.958 -> 0.941* (vs DT 0.992); k=60: 0.917 -> 0.979 (vs DT 1.031); k=100: 0.917 -> 0.979 (vs DT 1.031); k=150: 0.902 -> 0.841* (vs DT 0.886); k=200: 0.893 -> 0.830* (vs DT 0.875); k=300: 0.882 -> 0.838* (vs DT 0.883)

**Rice, paddy, TPE (XGBoost):** k=30: 0.844 -> 1.043 (vs DT 1.099); k=60: 0.806 -> 1.024 (vs DT 1.080); k=100: 0.806 -> 1.024 (vs DT 1.080); k=150: 0.785 -> 1.046 (vs DT 1.102); k=200: 0.785 -> 1.046 (vs DT 1.102); k=300: 0.785 -> 1.046 (vs DT 1.102)

**Wheat, CMA-ES (LightGBM):** k=30: 0.899 -> 0.890 (vs DT 1.117); k=60: 0.896 -> 0.897 (vs DT 1.127); k=100: 0.862 -> 0.785* (vs DT 0.986); k=150: 0.862 -> 0.785* (vs DT 0.986); k=200: 0.862 -> 0.785* (vs DT 0.986); k=300: 0.857 -> 0.788* (vs DT 0.989)

**Wheat, DE (LightGBM):** k=30: 0.945 -> 0.878* (vs DT 1.103); k=60: 0.945 -> 0.878* (vs DT 1.103); k=100: 0.920 -> 0.772* (vs DT 0.970); k=150: 0.884 -> 0.787* (vs DT 0.988); k=200: 0.871 -> 0.800* (vs DT 1.004); k=300: 0.871 -> 0.800* (vs DT 1.004)

**Wheat, GP-BO (LightGBM):** k=30: 0.895 -> 0.791* (vs DT 0.993); k=60: 0.874 -> 0.801 (vs DT 1.007); k=100: 0.857 -> 0.785 (vs DT 0.987); k=150: 0.818 -> 0.961 (vs DT 1.207); k=200: 0.812 -> 0.979 (vs DT 1.230); k=300: 0.812 -> 0.979 (vs DT 1.230)

**Wheat, TPE (LightGBM):** k=30: 0.837 -> 0.969 (vs DT 1.217); k=60: 0.829 -> 0.956 (vs DT 1.201); k=100: 0.807 -> 1.005 (vs DT 1.262); k=150: 0.805 -> 1.084 (vs DT 1.361); k=200: 0.796 -> 1.006 (vs DT 1.264); k=300: 0.784 -> 1.004 (vs DT 1.262)

