@echo off
setlocal
cd /d "%~dp0"
python dev.py --inference
if errorlevel 1 pause
