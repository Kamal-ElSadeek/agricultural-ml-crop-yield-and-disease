@echo off
setlocal EnableDelayedExpansion
title Paper 1 - unified yield benchmark

REM ============================================================================
REM  run_paper1.bat  -  runs Paper1_R1_unified_benchmark.ipynb headless and keeps
REM  an executed copy (with outputs) and a log for every run.
REM
REM  Keep this file and the notebook in  Paper1_Yield_Project\02_code\rerun\
REM
REM  Usage (double-click = full run):
REM     run_paper1.bat                 full run: raw -> audit -> clean -> report, all models, seeds 17,42,1337
REM     run_paper1.bat quick           smoke test (1 seed, 5 epochs, 50 trees) into 08_rerun_outputs_QUICK
REM     run_paper1.bat raw             only the raw (as-published) arm
REM     run_paper1.bat audit           only the data audit
REM     run_paper1.bat clean           only the de-duplicated arm
REM     run_paper1.bat report          rebuild tables and figures from the prediction files on disk
REM     run_paper1.bat status          count prediction files per arm / protocol (no run)
REM  Optional second argument = models, comma-separated, no spaces, e.g.
REM     run_paper1.bat raw RandomForest,XGBoost,LSTM
REM  Finished models are skipped on a rerun (resume after a crash). To recompute: set P1_FORCE=1 before running.
REM  Models: Persistence Drift RandomForest ExtraTrees GradientBoosting AdaBoost SVR StackedEnsemble XGBoost
REM          DNN CNN LSTM GRU TCN TST TST_Country
REM ============================================================================

set "ENV_NAME=agri"
set "HERE=%~dp0"
set "NB=Paper1_R1_unified_benchmark.ipynb"
for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
if not exist "%ROOT%\01_data\yield_df.csv" (echo [ERROR] %ROOT%\01_data\yield_df.csv not found & pause & exit /b 1)
if not exist "%ROOT%\09_executed_notebooks" mkdir "%ROOT%\09_executed_notebooks"
if not exist "%ROOT%\10_logs" mkdir "%ROOT%\10_logs"
for /f %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"

REM ---------------------------------------------------------------- find python (conda env first, then PATH)
set "PY="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\AppData\Local\miniconda3" ^
            "%USERPROFILE%\AppData\Local\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do (
  if not defined PY if exist "%%~D\envs\%ENV_NAME%\python.exe" set "PY=%%~D\envs\%ENV_NAME%\python.exe"
)
if not defined PY for /f "delims=" %%p in ('where python 2^>nul') do if not defined PY set "PY=%%p"
if not defined PY (echo [ERROR] No python found. Edit ENV_NAME at the top of this file. & pause & exit /b 1)
echo python: %PY%

REM ---------------------------------------------------------------- arguments -> settings read by the notebook
set "P1_STAGES="
set "MODE=%~1"
if "%MODE%"=="" set "MODE=all"
set "P1_MODELS=%~2"
if "%P1_MODELS%"=="" set "P1_MODELS=all"
set "P1_QUICK=0"
if /i "%MODE%"=="all"    set "P1_STAGES=raw,audit,clean,report"
if /i "%MODE%"=="quick"  (set "P1_STAGES=raw,audit,clean,report" & set "P1_QUICK=1")
if /i "%MODE%"=="raw"    set "P1_STAGES=raw"
if /i "%MODE%"=="audit"  set "P1_STAGES=audit"
if /i "%MODE%"=="clean"  set "P1_STAGES=clean"
if /i "%MODE%"=="report" set "P1_STAGES=report"
if /i "%MODE%"=="status" goto :status
if not defined P1_STAGES (echo [ERROR] unknown mode "%MODE%" & exit /b 1)
set "P1_ROOT=%ROOT%"

REM ---------------------------------------------------------------- packages
"%PY%" -c "import nbconvert, nbclient, ipykernel" 2>nul || "%PY%" -m pip install -q nbconvert nbclient ipykernel
"%PY%" -c "import xgboost" 2>nul || "%PY%" -m pip install -q xgboost
"%PY%" -c "import openpyxl, matplotlib" 2>nul || "%PY%" -m pip install -q openpyxl matplotlib
"%PY%" -c "import tensorflow" 2>nul || echo [WARN] tensorflow not found in this environment: neural models will be skipped.

REM ---------------------------------------------------------------- run
set "LOG=%ROOT%\10_logs\paper1_%MODE%_%TS%.log"
set "EXE=Paper1_R1_unified_benchmark_%MODE%_%TS%.ipynb"
echo [%date% %time%] mode=%MODE% stages=%P1_STAGES% models=%P1_MODELS% quick=%P1_QUICK% > "%LOG%"
echo Running %NB%  (mode %MODE%) - log: %LOG%
pushd "%HERE%"
"%PY%" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 ^
       --output-dir "%ROOT%\09_executed_notebooks" --output "%EXE%" "%NB%" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
popd
if "%RC%"=="0" (
  echo [OK] finished. Executed notebook: %ROOT%\09_executed_notebooks\%EXE%
  echo [%date% %time%] OK >> "%LOG%"
) else (
  echo [FAILED] exit code %RC% - see %LOG% and the executed notebook for the failing cell.
  echo [%date% %time%] FAILED rc=%RC% >> "%LOG%"
)
goto :status_after

:status
:status_after
"%PY%" "%HERE%p1_status.py" "%ROOT%"
pause
