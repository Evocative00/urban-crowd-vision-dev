@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
set /p MAP=Map or aerial image full path (drag and drop): 
set "MAP=%MAP:"=%"
set /p DIST=Known distance in meters: 
python register_v2_3_map_scale.py --profile "%PROFILE%" --map-image "%MAP%" --distance-meters %DIST% --source map_measurement
if errorlevel 1 (
  echo [ERROR] Map-scale registration failed.
  pause
  exit /b 1
)
echo [SUCCESS] Map scale saved.
pause
