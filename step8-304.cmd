@echo off
setlocal
cd /d "%~dp0"
call step8-expanded.cmd 304 "%~1"
exit /b %errorlevel%
