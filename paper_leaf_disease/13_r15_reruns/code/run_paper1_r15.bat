@echo off
setlocal EnableDelayedExpansion

REM ============================================================================
REM  run_paper1_r15.bat  -  runs Paper1_R15_reruns.ipynb and shows its live status
REM
REM  Keep this file next to Paper1_R15_reruns.ipynb, anywhere inside (or next to)
REM  the project folder that holds data\ and outputs_r10\  (e.g. codeAgri\revision\).
REM
REM  Double-click = run everything. This window is the MONITOR: it refreshes the
REM  status every 60 s (press any key to refresh now). The notebook itself runs in a
REM  second, minimised window called "Paper1 R15 - worker".
REM  Closing THIS window does not stop the run; closing the WORKER window does.
REM  Start this file again at any time: it resumes, or only shows the status if the
REM  worker is still running.
REM
REM  Usage:
REM     run_paper1_r15.bat               everything (stages A-I), about 4.5 days
REM     run_paper1_r15.bat nofinetune    everything except stage I, about 13 h
REM     run_paper1_r15.bat finetune      only stage I (fine-tuning candidates)
REM     run_paper1_r15.bat stages A,C,F  only the listed stages
REM     run_paper1_r15.bat status        only show the status (no run)
REM     run_paper1_r15.bat list          list the jobs and what is done (quick)
REM     run_paper1_r15.bat analysis      rebuild tables, figures and ANSWERS.md only
REM ============================================================================

set "ENV_NAME=agri"
set "HERE=%~dp0"
set "NB=Paper1_R15_reruns.ipynb"
if /i "%~1"=="__worker" goto :worker
title Paper1 R15 - monitor

REM ---------------------------------------------------------------- find the project folder (walk up)
set "ROOT="
set "D=%HERE:~0,-1%"
:up
if exist "%D%\data\" if exist "%D%\outputs_r10\" set "ROOT=%D%"
if not defined ROOT if exist "%D%\codeAgri\data\" if exist "%D%\codeAgri\outputs_r10\" set "ROOT=%D%\codeAgri"
if defined ROOT goto :rootfound
for %%I in ("%D%\..") do set "P=%%~fI"
if /i "!P!"=="!D!" goto :rootdefault
set "D=!P!"
goto :up
:rootdefault
set "ROOT=C:\Users\AUC\Documents\Kamal\codeAgri"
if not exist "%ROOT%\data\" (
  echo [ERROR] Could not find the project folder ^(data\ and outputs_r10\^) above %HERE%
  echo         Edit the line  set "ROOT=..."  near the top of this file.
  pause & exit /b 1
)
:rootfound
set "P1_ROOT=%ROOT%"
set "OUTD=%ROOT%\outputs_r15"
set "STAT=%OUTD%\STATUS.md"
if not exist "%OUTD%\logs" mkdir "%OUTD%\logs"
if not exist "%OUTD%\_status" mkdir "%OUTD%\_status"
if not exist "%OUTD%\executed" mkdir "%OUTD%\executed"
echo project folder: %ROOT%

REM ---------------------------------------------------------------- settings read by the notebook
set "MODE=%~1"
if "%MODE%"=="" set "MODE=all"
set "P1R15_MODE=run"
set "P1R15_ONLY="
set "P1R15_SKIP="
if /i "%MODE%"=="all"        set "P1R15_MODE=run"
if /i "%MODE%"=="nofinetune" set "P1R15_SKIP=I"
if /i "%MODE%"=="finetune"   set "P1R15_ONLY=I"
if /i "%MODE%"=="stages"     set "P1R15_ONLY=%~2"
if /i "%MODE%"=="list"       set "P1R15_MODE=list"
if /i "%MODE%"=="analysis"   set "P1R15_MODE=analysis"
if /i "%MODE%"=="status"     goto :monitor

REM ---------------------------------------------------------------- already running? then only monitor
tasklist /v /fi "WINDOWTITLE eq Paper1 R15 - worker*" 2>nul | find /i "cmd.exe" >nul
if not errorlevel 1 (
  echo The worker is already running - showing its status.
  timeout /t 3 >nul
  goto :monitor
)

REM ---------------------------------------------------------------- find python (conda env first, then PATH)
set "PY="
for %%D in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\AppData\Local\miniconda3" ^
            "%USERPROFILE%\AppData\Local\anaconda3" "%USERPROFILE%\AppData\Local\Continuum\anaconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3") do (
  if not defined PY if exist "%%~D\envs\%ENV_NAME%\python.exe" set "PY=%%~D\envs\%ENV_NAME%\python.exe"
)
if not defined PY for /f "delims=" %%p in ('where python 2^>nul') do if not defined PY set "PY=%%p"
if not defined PY (echo [ERROR] No python found. Edit ENV_NAME at the top of this file. & pause & exit /b 1)
echo python: %PY%
"%PY%" -c "import tensorflow" 2>nul || (echo [ERROR] TensorFlow is not installed in %PY% & pause & exit /b 1)
"%PY%" -c "import nbconvert, nbclient, ipykernel" 2>nul || "%PY%" -m pip install -q nbconvert nbclient ipykernel
"%PY%" -c "import matplotlib, PIL" 2>nul || "%PY%" -m pip install -q matplotlib pillow
set "PY=%PY%"

REM ---------------------------------------------------------------- start the worker in its own window
for /f %%t in ('powershell -nologo -noprofile -command "Get-Date -Format yyyyMMdd_HHmm"') do set "TS=%%t"
set "TS=%TS%"
if exist "%OUTD%\_status\worker_exit.txt" del /q "%OUTD%\_status\worker_exit.txt"
echo starting the worker (mode %MODE%) ...
start "Paper1 R15 - worker" /min cmd /c ""%~f0" __worker"
timeout /t 5 >nul
if /i "%P1R15_MODE%"=="list" goto :waitquick
if /i "%P1R15_MODE%"=="analysis" goto :waitquick
goto :monitor

:waitquick
if exist "%OUTD%\_status\worker_exit.txt" goto :ended
timeout /t 5 >nul
goto :waitquick

REM ---------------------------------------------------------------- monitor loop
:monitor
cls
echo ==================================================================================
echo  Paper 1 R15 - live status   (refresh every 60 s, any key = now; closing this
echo  window does NOT stop the run - the run is the minimised "Paper1 R15 - worker")
echo ==================================================================================
if exist "%STAT%" (type "%STAT%") else (echo waiting for the notebook to start ...)
echo.
echo ---------------------------------------------------------------- last log lines
powershell -nologo -noprofile -command "$f = Get-ChildItem -Path '%OUTD%\logs' -Filter 'run_*.log' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1; if ($f) { Get-Content -Path $f.FullName -Tail 10 }"
if exist "%OUTD%\_status\worker_exit.txt" goto :ended
tasklist /v /fi "WINDOWTITLE eq Paper1 R15 - worker*" 2>nul | find /i "cmd.exe" >nul
if errorlevel 1 if /i "%MODE%"=="status" (
  echo.
  echo No worker is running. Start this file without "status" to run.
  pause & exit /b 0
)
timeout /t 60 >nul
goto :monitor

:ended
set /p RC=<"%OUTD%\_status\worker_exit.txt"
echo.
echo ---------------------------------------------------------------- end of the log
powershell -nologo -noprofile -command "$f = Get-ChildItem -Path '%OUTD%\logs' -Filter 'run_*.log' -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1; if ($f) { Get-Content -Path $f.FullName -Tail 25 }"
echo.
echo ==================================================================================
if "%RC%"=="0" (
  echo  FINISHED. Results: %OUTD%   ^(STATUS.md, ANSWERS.md, review\, analysis\, supplement\, figures\^)
  echo  Zip the whole outputs_r15 folder and send it back.
) else (
  echo  The notebook stopped with an error ^(exit code %RC%^).
  echo  See %OUTD%\logs and the executed notebook in %OUTD%\executed. Start this file again to resume.
)
echo ==================================================================================
pause
exit /b 0

REM ---------------------------------------------------------------- worker (runs in the second window)
:worker
title Paper1 R15 - worker
set "NBLOG=%OUTD%\logs\nbconvert_%MODE%_%TS%.log"
echo [%date% %time%] worker start mode=%MODE% only=%P1R15_ONLY% skip=%P1R15_SKIP% > "%NBLOG%"
pushd "%HERE%"
"%PY%" -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=600 ^
       --ExecutePreprocessor.kernel_name=python3 --output-dir "%OUTD%\executed" ^
       --output "Paper1_R15_reruns_%MODE%_%TS%.ipynb" "%NB%" >> "%NBLOG%" 2>&1
set "RC=%ERRORLEVEL%"
popd
echo [%date% %time%] worker end rc=%RC% >> "%NBLOG%"
> "%OUTD%\_status\worker_exit.txt" echo %RC%
exit /b %RC%
