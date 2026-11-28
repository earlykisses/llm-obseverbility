@echo off
rem Live demo in this window (needs start.bat first). Add --drill to also show a Qdrant outage and recovery.
title LLM Observability - live demo
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
".venv\Scripts\python.exe" -m scripts.demo %*
echo.
pause
