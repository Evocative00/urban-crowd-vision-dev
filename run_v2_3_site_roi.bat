@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
python create_v2_3_site_roi.py --profile "%PROFILE%"
if errorlevel 1 (
  echo [ERROR] Site ROI creation failed.
  pause
  exit /b 1
)
echo [SUCCESS] Site ROI saved.
pause
