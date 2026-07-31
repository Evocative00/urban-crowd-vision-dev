@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
set /p MAP=Map or aerial image full path (drag and drop): 
set "MAP=%MAP:"=%"
python register_v2_3_control_points.py --profile "%PROFILE%" --map-image "%MAP%"
if errorlevel 1 (
  echo [ERROR] Control-point registration failed.
  pause
  exit /b 1
)
echo [SUCCESS] Video-map control points saved.
pause
