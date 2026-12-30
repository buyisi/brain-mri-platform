@echo off
setlocal
title MRI - STEP 9 - Docker Start
echo MRI - STEP 9 - Docker Start
cd /d "%~dp0"
python -u deploy.py --open
if errorlevel 1 pause
