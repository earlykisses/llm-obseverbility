@echo off
rem Stop all services (data is kept). Use: stop.bat -Down  to also remove the containers.
title LLM Observability - stop
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\stop.ps1" %*
echo.
pause
