@echo off
setlocal
cd /d "%~dp0"
if exist "outputs\step4\index.html" goto show
if not exist "outputs\step3\summary.json" (
  echo Please run step3.cmd first.
  pause
  exit /b 1
)
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "outputs\step4\best.pt" (
  "%PY%" -m training.report
) else (
  "%PY%" -u -m training
)
if errorlevel 1 (
  echo See README.md for the PyTorch setup and recovery instructions.
  pause
  exit /b 1
)
:show
start "" "%~dp0outputs\step4\index.html"
