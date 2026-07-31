@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
set /p FRAME=Frame index for scale check (default 0): 
if "%FRAME%"=="" set "FRAME=0"
python measure_v2_3_person_scale.py --profile "%PROFILE%" --frame-index %FRAME% --imgsz 1280
if errorlevel 1 (
  echo [ERROR] Manual person-scale check failed.
  pause
  exit /b 1
)
echo [SUCCESS] Manual far-person scale saved.
pause
