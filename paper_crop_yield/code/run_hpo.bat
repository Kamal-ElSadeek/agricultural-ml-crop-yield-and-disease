@echo off
setlocal EnableDelayedExpansion
title Paper 1 - hyperparameter optimisation (R2)

REM ============================================================================
REM  run_hpo.bat  -  runs Paper1_R2_hpo.ipynb headless; executed copy -> 09_executed_notebooks, log -> 10_logs,
REM  results -> 11_hpo_outputs (tables\hpo_results.csv, figures\hpo_ratio.png, studies\optuna.db).
REM  Keep this file and the notebook in  Paper1_Yield_Project\02_code\rerun\
REM
REM  Usage:
REM     run_hpo.bat quick        smoke test: 3 trials (2 for neural), 1 seed, all groups -> 11_hpo_outputs_QUICK
REM     run_hpo.bat baselines    persistence, drift, linear trend, mean growth, damped ETS, Theta   (minutes)
REM     run_hpo.bat trees        RF, ET, GB, AdaBoost, SVR, XGBoost, LightGBM, PARC - 60 trials x 3 crops (~1-2 h CPU)
REM     run_hpo.bat neural       DNN, LSTM, GRU, TCN, TST - 30 trials x 3 crops (on this PC; several hours)
REM     run_hpo.bat extra        TabPFN and Chronos-Bolt if installed (no tuning)
REM     run_hpo.bat report       rebuild the results table and figure from the prediction files
REM     run_hpo.bat all          baselines, trees, neural, report  (default when double-clicked)
REM  Optional second argument = models, comma-separated, no spaces:   run_hpo.bat trees PARC,LightGBM
REM  Optional third argument  = crops:                                run_hpo.bat trees PARC wheat,rice
REM  Interrupted? Run the same command again: studies resume from optuna.db, finished models are skipped.
REM  More trials: set HPO_TRIALS=100 (and HPO_TRIALS_NN=50) before running. Recompute finals: set HPO_FORCE=1
REM ============================================================================

set "ENV_NAME=agri"
set "HERE=%~dp0"
set "NB=Paper1_R2_hpo.ipynb"
for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\01_data\yield_df.csv" (echo [ERROR] %ROOT%\01_data\yield_df.csv not found & pause & exit /b 1)
if not exist "%ROOT%\09_executed_notebooks" mkdir "%ROOT%\09_executed_notebooks"
if not exist "%ROOT%\10_logs" mkdir "%ROOT%\10_logs"
for /f %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"

set "PY="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\AppData\Local\miniconda3" ^
            "%USERPROFILE%\AppData\Local\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do (
  if not defined PY if exist "%%~D\envs\%ENV_NAME%\python.exe" set "PY=%%~D\envs\%ENV_NAME%\python.exe"
)
if not defined PY for /f "delims=" %%p in ('where python 2^>nul') do if not defined PY set "PY=%%p"
if not defined PY (echo [ERROR] No python found. Edit ENV_NAME at the top of this file. & pause & exit /b 1)
echo python: %PY%

set "HPO_GROUPS="
set "HPO_QUICK=0"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=all"
set "HPO_MODELS=%~2"
if "%HPO_MODELS%"=="" set "HPO_MODELS=all"
set "HPO_CROPS=%~3"
if "%HPO_CROPS%"=="" set "HPO_CROPS=all"
if /i "%MODE%"=="all"       set "HPO_GROUPS=baselines,trees,neural,report"
if /i "%MODE%"=="quick"     (set "HPO_GROUPS=baselines,trees,neural,report" & set "HPO_QUICK=1")
if /i "%MODE%"=="baselines" set "HPO_GROUPS=baselines,report"
if /i "%MODE%"=="trees"     set "HPO_GROUPS=trees,report"
if /i "%MODE%"=="neural"    set "HPO_GROUPS=neural,report"
if /i "%MODE%"=="extra"     set "HPO_GROUPS=extra,report"
if /i "%MODE%"=="report"    set "HPO_GROUPS=report"
if not defined HPO_GROUPS (echo [ERROR] unknown mode "%MODE%" & exit /b 1)
set "P1_ROOT=%ROOT%"

"%PY%" -c "import nbconvert, nbclient, ipykernel" 2>nul || "%PY%" -m pip install -q nbconvert nbclient ipykernel
"%PY%" -c "import optuna" 2>nul || "%PY%" -m pip install -q optuna
"%PY%" -c "import lightgbm" 2>nul || "%PY%" -m pip install -q lightgbm
"%PY%" -c "import statsmodels" 2>nul || "%PY%" -m pip install -q statsmodels
"%PY%" -c "import xgboost" 2>nul || "%PY%" -m pip install -q xgboost
"%PY%" -c "import matplotlib" 2>nul || "%PY%" -m pip install -q matplotlib
"%PY%" -c "import tensorflow" 2>nul || echo [WARN] tensorflow not found: neural models will be skipped.

set "LOG=%ROOT%\10_logs\hpo_%MODE%_%TS%.log"
set "EXE=Paper1_R2_hpo_%MODE%_%TS%.ipynb"
echo [%date% %time%] mode=%MODE% groups=%HPO_GROUPS% models=%HPO_MODELS% crops=%HPO_CROPS% quick=%HPO_QUICK% > "%LOG%"
echo Running %NB% (mode %MODE%) - log: %LOG%
pushd "%HERE%"
"%PY%" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 ^
       --output-dir "%ROOT%\09_executed_notebooks" --output "%EXE%" "%NB%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
popd
if "%RC%"=="0" (
  echo [OK] finished. Results: %ROOT%\11_hpo_outputs\tables\hpo_results.csv
  echo Executed notebook ^(open it to see the printed tables^): %ROOT%\09_executed_notebooks\%EXE%
  echo [%date% %time%] OK >> "%LOG%"
) else (
  echo [FAILED] exit code %RC% - see %LOG% and the executed notebook for the failing cell.
  echo [%date% %time%] FAILED rc=%RC% >> "%LOG%"
)
pause
