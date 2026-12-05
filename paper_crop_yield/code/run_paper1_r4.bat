@echo off
setlocal EnableDelayedExpansion

REM ============================================================================
REM  run_paper1_r4.bat  -  runs Paper1_R4_tuning_methods.ipynb (9 tuning methods vs persistence), watches it, and restarts it if it dies
REM
REM  Keep this file next to Paper1_R4_tuning_methods.ipynb inside the yield project folder
REM  (the folder that holds 01_data\yield_df.csv), e.g.  ...\02_code\rerun\
REM
REM  Double-click = a menu. This window is the MONITOR (refreshes every 60 s).
REM  The notebook runs in a second, minimised window "Paper1 R4 - worker". The worker
REM  is a watchdog: if the notebook process stops for any reason other than finishing,
REM  it waits 60 s and starts it again (up to 30 times). Finished work is never redone:
REM  saved predictions are reused and Optuna studies continue from their database.
REM
REM  To stop on purpose: menu option 5 (the run stops after its current step), or close
REM  the worker window. Closing the MONITOR window never stops the run.
REM
REM  Command-line modes:  all | quick | stages A,B | report | status | stop | resume
REM  Run only some methods:  set P2R4_METHODS=Grid,Random  before starting (default: all nine)
REM ============================================================================

set "ENV_NAME=agri"
set "HERE=%~dp0"
set "NB=Paper1_R4_tuning_methods.ipynb"
set "MAXTRY=30"
set "STARTUP=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Paper1_R4_autoresume.bat"
if /i "%~1"=="__worker" goto :worker
title Paper1 R4 - monitor

REM ---------------------------------------------------------------- find the project folder (walk up to 01_data\yield_df.csv)
set "ROOT="
set "D=%HERE:~0,-1%"
:up
if exist "%D%\01_data\yield_df.csv" set "ROOT=%D%"
if defined ROOT goto :rootfound
for %%I in ("%D%\..") do set "P=%%~fI"
if /i "!P!"=="!D!" goto :noroot
set "D=!P!"
goto :up
:noroot
echo [ERROR] Could not find 01_data\yield_df.csv above %HERE%
pause & exit /b 1
:rootfound
set "P2_ROOT=%ROOT%"
echo project folder: %ROOT%

REM ---------------------------------------------------------------- mode: argument, or a menu when double-clicked
set "MODE=%~1"
set "ARG2=%~2"
if not "%MODE%"=="" goto :havemode
echo.
echo   1  quick test (about 40 minutes, separate output folder)
echo   2  full run, or continue the full run where it stopped (about 1.5-2 days in total)
echo   3  rebuild the report from the results on disk
echo   4  only show the status of a run
echo   5  stop the run after its current step
echo   6  continue automatically after the laptop restarts  (on / off)
echo.
choice /c 123456 /n /m "Choose 1-6: "
set "C=%ERRORLEVEL%"
if "%C%"=="1" set "MODE=quick"
if "%C%"=="2" set "MODE=all"
if "%C%"=="3" set "MODE=report"
if "%C%"=="4" set "MODE=status"
if "%C%"=="5" set "MODE=stop"
if "%C%"=="6" goto :toggleauto
:havemode
if /i "%MODE%"=="resume" set "MODE=all"
set "P2R4_STAGES=A,L,B,C"
set "P2R4_QUICK=0"
if /i "%MODE%"=="stages" set "P2R4_STAGES=%ARG2%"
if /i "%MODE%"=="quick"  set "P2R4_QUICK=1"
if /i "%MODE%"=="report" set "P2R4_STAGES=C"
set "OUTD=%ROOT%\13_r4_outputs"
if "%P2R4_QUICK%"=="1" set "OUTD=%ROOT%\13_r4_outputs_QUICK"
set "STAT=%OUTD%\STATUS.md"
set "LOCK=%OUTD%\_status\worker.lock"
set "STOPF=%OUTD%\_status\stop.txt"
set "RESTARTS=%OUTD%\logs\restarts.log"
if not exist "%OUTD%\logs" mkdir "%OUTD%\logs"
if not exist "%OUTD%\_status" mkdir "%OUTD%\_status"
if not exist "%ROOT%\09_executed_notebooks" mkdir "%ROOT%\09_executed_notebooks"
echo mode: %MODE%   output: %OUTD%
if /i "%MODE%"=="status" goto :monitor
if /i "%MODE%"=="stop" (
  > "%STOPF%" echo stop requested %date% %time%
  echo Stop requested. The run ends after the step it is doing now; the watchdog will not restart it.
  echo Choose 2 later to continue from where it stopped.
  pause & exit /b 0
)
if /i "%MODE%"=="all" if exist "%OUTD%\_status\finished.txt" (
  echo The full run has already finished. Choose 3 to rebuild the report.
  if exist "%STARTUP%" del /q "%STARTUP%"
  pause & exit /b 0
)

REM ---------------------------------------------------------------- already running? (watchdog window or notebook process present)
call :isrunning
if "%RUNNING%"=="1" (
  echo A run is already going - showing its status.
  timeout /t 3 >nul
  goto :monitor
)

REM ---------------------------------------------------------------- python (conda env first, then PATH) and packages
echo looking for python ...
set "PY="
for %%E in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\AppData\Local\miniconda3" ^
            "%USERPROFILE%\AppData\Local\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do (
  if not defined PY if exist "%%~E\envs\%ENV_NAME%\python.exe" set "PY=%%~E\envs\%ENV_NAME%\python.exe"
)
if not defined PY for /f "delims=" %%p in ('where python 2^>nul') do if not defined PY set "PY=%%p"
if not defined PY (echo [ERROR] No python found. Edit ENV_NAME at the top of this file. & pause & exit /b 1)
echo python: %PY%
echo checking packages ...
"%PY%" -c "import nbconvert, nbclient, ipykernel" 2>nul || "%PY%" -m pip install -q nbconvert nbclient ipykernel
"%PY%" -c "import optuna" 2>nul || "%PY%" -m pip install -q optuna
"%PY%" -c "import lightgbm" 2>nul || "%PY%" -m pip install -q lightgbm
"%PY%" -c "import statsmodels" 2>nul || "%PY%" -m pip install -q statsmodels
"%PY%" -c "import xgboost" 2>nul || "%PY%" -m pip install -q xgboost
"%PY%" -c "import matplotlib" 2>nul || "%PY%" -m pip install -q matplotlib
"%PY%" -c "import cmaes" 2>nul || "%PY%" -m pip install -q cmaes
"%PY%" -c "import scipy" 2>nul || "%PY%" -m pip install -q scipy
"%PY%" -c "import tabulate" 2>nul || "%PY%" -m pip install -q tabulate
set "PY=%PY%"

for /f %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"
set "TS=%TS%"
if exist "%OUTD%\_status\worker_exit.txt" del /q "%OUTD%\_status\worker_exit.txt"
if exist "%STOPF%" del /q "%STOPF%"
> "%LOCK%" echo %TS%
echo starting the worker (mode %MODE%, stages %P2R4_STAGES%) ...
start "Paper1 R4 - worker" /min cmd /c ""%~f0" __worker"
timeout /t 5 >nul

REM ---------------------------------------------------------------- monitor loop
:monitor
cls
echo ==================================================================================
echo  Paper 2 R3 - live status   (refresh every 60 s, any key = now; closing this
echo  window does NOT stop the run - the run is the minimised "Paper1 R4 - worker")
echo ==================================================================================
if exist "%STAT%" (type "%STAT%") else (echo waiting for the notebook to start ...)
echo.
if exist "%RESTARTS%" (
  echo ---------------------------------------------------------------- restarts by the watchdog
  powershell -nologo -noprofile -command "Get-Content -Path '%RESTARTS%' -Tail 5"
)
if exist "%STARTUP%" (echo [auto-continue after a laptop restart: ON]) else (echo [auto-continue after a laptop restart: off - menu option 6])
echo ---------------------------------------------------------------- last log lines
powershell -nologo -noprofile -command "$f = Get-ChildItem -Path '%OUTD%\logs' -Filter 'run_*.log' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1; if ($f) { Get-Content -Path $f.FullName -Tail 10 }"
if exist "%OUTD%\_status\worker_exit.txt" goto :ended
if /i "%MODE%"=="status" (
  call :isrunning
  if "!RUNNING!"=="0" (
    echo.
    echo No run is going. Start this file again and choose 2 to continue the full run.
    pause & exit /b 0
  )
)
timeout /t 60 >nul
goto :monitor

:ended
set /p RC=<"%OUTD%\_status\worker_exit.txt"
echo.
echo ==================================================================================
if "%RC%"=="0" (
  echo  FINISHED. Results: %OUTD%   ^(STATUS.md, SUMMARY.md, C_report\, A_tuning\, L_budget\, B_rolling\^)
  echo  Zip the whole output folder and put it in Farm research.
) else (
  echo  The run stopped ^(last exit code %RC%^) and was not restarted - see logs\restarts.log.
  echo  Start this file again and choose 2 to continue from where it stopped.
)
echo ==================================================================================
pause
exit /b 0

REM ---------------------------------------------------------------- auto-continue after a laptop restart (Startup folder, no admin rights)
:toggleauto
if exist "%STARTUP%" (
  del /q "%STARTUP%"
  echo Auto-continue after restart: OFF
) else (
  > "%STARTUP%" echo @echo off
  >> "%STARTUP%" echo cd /d "%HERE%"
  >> "%STARTUP%" echo call "%~f0" resume
  echo Auto-continue after restart: ON
  echo After the laptop restarts and you log in, the run continues by itself.
  echo It switches itself off when the full run has finished.
)
pause & exit /b 0

REM ---------------------------------------------------------------- running = a watchdog window or the notebook process exists
:isrunning
set "RUNNING=0"
powershell -nologo -noprofile -command "$p = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object { ($_.Name -eq 'cmd.exe' -or $_.Name -eq 'python.exe') -and $_.ProcessId -ne $PID -and $_.CommandLine -and ($_.CommandLine -like '*run_paper1_r4.bat*__worker*' -or $_.CommandLine -like '*nbconvert*Paper1_R4_tuning_methods.ipynb*') }; if ($p) { exit 0 } else { exit 1 }"
if not errorlevel 1 set "RUNNING=1"
exit /b 0

REM ---------------------------------------------------------------- worker = watchdog (runs in the second window)
:worker
title Paper1 R4 - worker
set /a TRY=0
:again
set /a TRY+=1
set "P2R4_ATTEMPT=!TRY!"
set "NBLOG=%OUTD%\logs\nbconvert_%MODE%_%TS%_try!TRY!.log"
echo [%date% %time%] attempt !TRY! start mode=%MODE% stages=%P2R4_STAGES% quick=%P2R4_QUICK% > "!NBLOG!"
>> "%RESTARTS%" echo [%date% %time%] attempt !TRY! started
pushd "%HERE%"
"%PY%" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=600 ^
       --ExecutePreprocessor.kernel_name=python3 --output-dir "%ROOT%\09_executed_notebooks" ^
       --output "Paper1_R4_tuning_methods_%MODE%_%TS%_try!TRY!.ipynb" "%NB%" >> "!NBLOG!" 2>&1
set "RC=!ERRORLEVEL!"
popd
echo [%date% %time%] attempt !TRY! ended rc=!RC! >> "!NBLOG!"
>> "%RESTARTS%" echo [%date% %time%] attempt !TRY! ended, exit code !RC!
if "!RC!"=="0" goto :wdone
if exist "%STOPF%" (>> "%RESTARTS%" echo [%date% %time%] stop requested - not restarting & goto :wdone)
if !TRY! GEQ %MAXTRY% (>> "%RESTARTS%" echo [%date% %time%] %MAXTRY% attempts used - giving up & goto :wdone)
>> "%RESTARTS%" echo [%date% %time%] restarting in 60 s
timeout /t 60 /nobreak >nul
goto :again
:wdone
> "%OUTD%\_status\worker_exit.txt" echo !RC!
if exist "%LOCK%" del /q "%LOCK%"
if "!RC!"=="0" if /i "%MODE%"=="all" if exist "%STARTUP%" del /q "%STARTUP%"
exit /b !RC!
