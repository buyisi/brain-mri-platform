@echo off
setlocal
cd /d "%~dp0"
set "MRI_WEIGHTS=%CD%\outputs\expanded-v1\best.pt"
if "%~1"=="304" set "MRI_WEIGHTS=%CD%\outputs\expanded-v2\best.pt"
if "%~1"=="sampling" set "MRI_WEIGHTS=%CD%\outputs\sampling-v1\best.pt"
if "%~1"=="hard-negative" set "MRI_WEIGHTS=%CD%\outputs\hard-negative-v1\best.pt"
if "%~1"=="guarded" set "MRI_WEIGHTS=%CD%\outputs\hard-negative-v1\guarded\best.pt"
python -c "import os, sys, json, hashlib, pathlib; w=pathlib.Path(os.environ['MRI_WEIGHTS']); d=w.parent; r=json.loads((d/'comparison.json').read_text(encoding='utf-8')); sys.exit(0 if r['threshold']==.5 and r['locked']['round'] > 0 and r['locked']['best_sha256']==hashlib.sha256(w.read_bytes()).hexdigest() else 1)"
if errorlevel 1 goto missing
if "%~2"=="--verify-only" exit /b 0
call step8.cmd
exit /b %errorlevel%
:missing
echo Missing or unverified expanded model. Run step8.cmd for the active model.
if "%~2"=="--verify-only" exit /b 1
pause
exit /b 1
