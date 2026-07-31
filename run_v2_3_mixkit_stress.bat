@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv not found.
  pause
  exit /b 1
)
if not exist "data\raw_videos\crossing.mp4" (
  echo [ERROR] data\raw_videos\crossing.mp4 not found.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python run_v2_3_mixkit_stress.py --input "data\raw_videos\crossing.mp4" --device 0
if errorlevel 1 (
  echo [ERROR] Mixkit stress/demo run failed.
  pause
  exit /b 1
)
echo [SUCCESS] Mixkit full stress/demo completed.
pause
