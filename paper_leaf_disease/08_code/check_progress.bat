@echo off
REM Double-click: LIVE monitor of the overnight run (refreshes every 30 s). Read-only.
REM Closing this window does NOT stop the run.
powershell -nologo -noprofile -ExecutionPolicy Bypass -File "%~dp0check_progress.ps1" -Interval 30
