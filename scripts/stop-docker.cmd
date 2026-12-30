@echo off
setlocal
title MRI - Docker Stop
echo MRI - Docker Stop
cd /d "%~dp0.." || exit /b 1
python -u deploy.py --stop
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
