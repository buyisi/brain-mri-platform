@echo off
setlocal
set VITE_DICOM_PORTAL=false
cd /d "%~dp0" || exit /b 1
python case_server.py --platform --open
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
