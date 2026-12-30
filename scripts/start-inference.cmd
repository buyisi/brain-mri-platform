@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
python dev.py --inference
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
