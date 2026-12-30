@echo off
setlocal
title MRI - Docker Start
echo MRI - Docker Start
cd /d "%~dp0.." || exit /b 1
python -u deploy.py --open
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
