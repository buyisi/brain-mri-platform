@echo off
setlocal
title MRI - STEP 9 - Docker Check
echo MRI - STEP 9 - Docker Check
cd /d "%~dp0"
python -u deploy.py --check
set result=%errorlevel%
pause
exit /b %result%
