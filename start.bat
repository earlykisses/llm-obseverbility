@echo off
rem One click: start Docker if needed, all services, health checks, then open the UI, Grafana, API docs and Langfuse.
title LLM Observability - start
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\start.ps1" %*
echo.
pause
