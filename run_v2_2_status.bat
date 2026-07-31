@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" v2_2_status.py --dataset "data\v2_2_eval\crossing_v2_2_24f"
pause
endlocal
