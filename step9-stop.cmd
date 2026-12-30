@echo off
setlocal
title MRI - STEP 9 - Docker Stop
echo MRI - STEP 9 - Docker Stop
cd /d "%~dp0"
python -u deploy.py --stop
if errorlevel 1 pause
