@echo off
setlocal
title MRI - Docker Check
echo MRI - Docker Check
cd /d "%~dp0.." || exit /b 1
python -u deploy.py --check
set result=%errorlevel%
pause
exit /b %result%
