@echo off
setlocal
cd /d "%~dp0"
call step8-expanded.cmd sampling "%~1"
exit /b %errorlevel%
