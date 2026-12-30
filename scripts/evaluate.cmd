@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if exist "outputs\step5\index.html" goto show
if not exist "outputs\step3\summary.json" (
  echo Please run scripts\preprocess.cmd first.
  pause
  exit /b 1
)
echo Evaluating baseline 2D U-Net from outputs\step4 ...
set "PY=python"
if exist "model-service\.venv\Scripts\python.exe" set "PY=model-service\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if exist "outputs\step5\results.json" (
  "%PY%" -m evaluation --report-only
) else if exist "outputs\step5\selection.json" (
  "%PY%" -u -m evaluation --evaluate-only
) else (
  "%PY%" -u -m evaluation
)
if errorlevel 1 (
  echo See README.md for setup and troubleshooting.
  pause
  exit /b 1
)
:show
start "" "%CD%\outputs\step5\index.html"
