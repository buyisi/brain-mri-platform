@echo off
setlocal
cd /d "%~dp0"
python case_server.py --open
if errorlevel 1 pause
