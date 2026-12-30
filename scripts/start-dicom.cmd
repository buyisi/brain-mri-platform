@echo off
setlocal
set VITE_DICOM_PORTAL=true
cd /d "%~dp0.." || exit /b 1
if exist "outputs\web-model.json" (
    python case_server.py --platform --open %*
) else if exist "outputs\step4\best.pt" (
    python case_server.py --platform --open %*
) else (
    python case_server.py --dicom-only --open %*
)
set "result=%errorlevel%"
if not "%result%"=="0" pause
exit /b %result%
