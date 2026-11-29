@echo off
rem  PPG blood-pressure pipeline: download -> check -> features -> train.
rem  Double-click to run. Safe to run again after a stop: it resumes.
rem  Options can be added after the name, e.g.  run_pipeline.bat --no-auto-fix

setlocal
cd /d "%~dp0"
title PPG pipeline (keep this window open)

where py >nul 2>nul
if %errorlevel%==0 (
    py -3 run_pipeline.py %*
) else (
    python run_pipeline.py %*
)

echo.
echo ------------------------------------------------------------------
echo  Finished. pipeline_summary.txt lists the files to attach.
echo  The full log is in the pipeline_logs folder.
echo ------------------------------------------------------------------
pause
