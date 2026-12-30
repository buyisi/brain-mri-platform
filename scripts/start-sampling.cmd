@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
call "scripts\start-experiment.cmd" sampling "%~1"
exit /b %errorlevel%
