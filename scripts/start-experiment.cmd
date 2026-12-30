@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if /i "%~1"=="--verify-only" goto valid
if not "%~1"=="" (
    for %%M in (104 304 sampling hard-negative guarded) do if /i "%~1"=="%%M" goto valid
    echo Usage: start-experiment.cmd [104^|304^|sampling^|hard-negative^|guarded] [--verify-only]
    exit /b 2
)
:valid
set "MRI_WEIGHTS=%CD%\outputs\expanded-v1\best.pt"
if /i "%~1"=="304" set "MRI_WEIGHTS=%CD%\outputs\expanded-v2\best.pt"
if /i "%~1"=="sampling" set "MRI_WEIGHTS=%CD%\outputs\sampling-v1\best.pt"
if /i "%~1"=="hard-negative" set "MRI_WEIGHTS=%CD%\outputs\hard-negative-v1\best.pt"
if /i "%~1"=="guarded" set "MRI_WEIGHTS=%CD%\outputs\hard-negative-v1\guarded\best.pt"
python -c "import os, sys, json, hashlib, pathlib; w=pathlib.Path(os.environ['MRI_WEIGHTS']); d=w.parent; r=json.loads((d/'comparison.json').read_text(encoding='utf-8')); sys.exit(0 if r['threshold']==.5 and r['locked']['round'] > 0 and r['locked']['best_sha256']==hashlib.sha256(w.read_bytes()).hexdigest() else 1)"
if errorlevel 1 goto missing
if /i "%~1"=="--verify-only" exit /b 0
if /i "%~2"=="--verify-only" exit /b 0
call ".\start.cmd"
exit /b %errorlevel%
:missing
echo Missing or unverified expanded model. Run start.cmd for the active model.
if /i "%~1"=="--verify-only" exit /b 1
if /i "%~2"=="--verify-only" exit /b 1
pause
exit /b 1
