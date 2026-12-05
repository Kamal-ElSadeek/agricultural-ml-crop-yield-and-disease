@echo off
setlocal EnableDelayedExpansion
title Paper 2 revision runs (overnight)

REM ============================================================================
REM  run_revision_overnight.bat
REM  Runs the Paper 2 revision notebooks one after the other, unattended:
REM     R9  manifest + duplicate audit        CPU   ~1 h
REM     R10 A rerun, nested, ladder, leakage   GPU+CPU ~3-5 h
REM     R3  frozen ConvNeXt control (lab)     GPU   ~7 h
REM     R11 confirmatory Plant Pathology 2020 GPU   ~5 h
REM     R12 statistics, tables, figures       CPU   minutes
REM  Total is about 16-18 h. If the night is not enough, just start this file
REM  again: R9 is skipped once finished, and R10 / R3 / R11 resume where they stopped.
REM
REM  Keep this file next to paper2_common.py and the five notebooks (any folder).
REM  BEFORE the first run:
REM    1. Accept the competition rules at kaggle.com/c/plant-pathology-2020-fgvc7/rules
REM    2. Open the R11 notebook, run ONLY sections 0 and 1 (writes preregistration.json),
REM       send that file to Maki and Anas. Without it this script skips R11 on purpose.
REM    3. Turn off automatic restarts for Windows Update tonight.
REM ============================================================================

set "PROJECT=C:\Users\AUC\Documents\Kamal\codeAgri"
REM notebooks are taken from the folder this .bat sits in (e.g. codeAgri\revision)
set "NBDIR=%~dp0"
set "ENV_NAME=agri"
set "KERNEL=agri"

REM ---- which notebooks to run (1 = run, 0 = skip) ----------------------------
set "RUN_R9=1"
set "RUN_R10=1"
set "RUN_R3=1"
set "RUN_R11=1"
set "RUN_R12=1"

cd /d "%PROJECT%" || (echo [ERROR] project folder not found: %PROJECT% & pause & exit /b 1)
if not exist logs mkdir logs
if not exist executed mkdir executed
for /f %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"
set "MASTER=logs\overnight_%TS%.log"

REM ---------------------------------------------------------------- find the env's python
set "PY="
for %%D in (
  "%USERPROFILE%\anaconda3"
  "%USERPROFILE%\miniconda3"
  "%USERPROFILE%\Anaconda3"
  "%USERPROFILE%\AppData\Local\miniconda3"
  "%USERPROFILE%\AppData\Local\anaconda3"
  "%USERPROFILE%\AppData\Local\Continuum\anaconda3"
  "C:\ProgramData\anaconda3"
  "C:\ProgramData\miniconda3"
) do (
  if not defined PY if exist "%%~D\envs\%ENV_NAME%\python.exe" set "PY=%%~D\envs\%ENV_NAME%\python.exe"
)
if not defined PY (
  echo [ERROR] Could not find the "%ENV_NAME%" environment. Edit PY by hand near the top of this file.
  pause & exit /b 1
)
call :log "python: %PY%"

REM ---------------------------------------------------------------- tools needed to run notebooks headless
"%PY%" -c "import nbconvert, nbclient" 2>nul || (
  call :log "installing nbconvert / nbclient into %ENV_NAME% ..."
  "%PY%" -m pip install -q nbconvert nbclient >> "%MASTER%" 2>&1
)

REM ---------------------------------------------------------------- keep the PC awake (mains power)
powercfg /change standby-timeout-ac 0   >nul 2>&1
powercfg /change hibernate-timeout-ac 0 >nul 2>&1
call :log "sleep and hibernate on mains power set to Never"

set "PYTHONUNBUFFERED=1"
set "FAILED="

REM ---------------------------------------------------------------- R9
if "%RUN_R9%"=="1" (
  if exist "outputs_r9\plantdoc_official_split_check.csv" (
    call :log "R9 already finished - skipped"
  ) else (
    call :runnb Paper2_R9_manifest_and_duplicate_audit
  )
)

REM ---------------------------------------------------------------- R10
if "%RUN_R10%"=="1" call :runnb Paper2_R10_A_rerun_nested_ladder_leakage

REM ---------------------------------------------------------------- R3 frozen (lab)
if "%RUN_R3%"=="1" call :runnb Paper2_R3_frozen_control_lab

REM ---------------------------------------------------------------- R11
if "%RUN_R11%"=="1" (
  if exist "outputs_r11\preregistration.json" (
    call :runnb Paper2_R11_confirmatory_PlantPathology2020
  ) else (
    call :log "R11 SKIPPED - preregistration.json missing. Run sections 0-1 of R11 by hand first."
    set "FAILED=!FAILED! R11(no-prereg)"
  )
)

REM ---------------------------------------------------------------- R12
if "%RUN_R12%"=="1" call :runnb Paper2_R12_statistics_tables_figures

call :log "ALL DONE. Problems: !FAILED!"
if defined FAILED (
  echo.
  echo Some notebooks failed or were skipped: !FAILED!
  echo Open the matching file in the logs folder; the traceback is at the end.
)
echo.
echo Executed notebooks are in "%PROJECT%\executed", logs in "%PROJECT%\logs".
pause
exit /b 0

REM ============================================================================
:runnb
set "NB=%~1"
if not exist "%NBDIR%%NB%.ipynb" (
  call :log "!NB! - notebook not found in %NBDIR%, skipped"
  set "FAILED=!FAILED! !NB!(missing)"
  exit /b 0
)
call :log "START !NB!"
"%PY%" -m jupyter nbconvert --to notebook --execute "%NBDIR%%NB%.ipynb" ^
    --ExecutePreprocessor.kernel_name=%KERNEL% ^
    --ExecutePreprocessor.timeout=-1 ^
    --ExecutePreprocessor.startup_timeout=600 ^
    --output-dir executed --output "!NB!_%TS%" > "logs\!NB!_%TS%.log" 2>&1
if errorlevel 1 (
  call :log "FAILED !NB! - see logs\!NB!_%TS%.log"
  set "FAILED=!FAILED! !NB!"
) else (
  call :log "OK     !NB!"
)
exit /b 0

:log
for /f "delims=" %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyy-MM-dd_HH:mm:ss"') do set "NOW=%%t"
echo [!NOW!] %~1
>> "%MASTER%" echo [!NOW!] %~1
exit /b 0
