@echo off
setlocal
cd /d "%~dp0"
if exist "outputs\step3\qc\index.html" (
  start "" "%~dp0outputs\step3\qc\index.html"
  exit /b 0
)
if not exist "model-service\.venv\Scripts\python.exe" (
  echo Please install the Python environment as described in README.md.
  pause
  exit /b 1
)
"model-service\.venv\Scripts\python.exe" -m preprocessing --show
if errorlevel 1 pause
