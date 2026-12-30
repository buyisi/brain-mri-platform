@echo off
setlocal
set VITE_DICOM_PORTAL=false
cd /d "%~dp0"
python case_server.py --platform --open
if errorlevel 1 pause
