@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
python inspect_v2_3_trial.py --profile "%PROFILE%" --device 0
if errorlevel 1 (
  echo [ERROR] Trial-video QC failed.
  pause
  exit /b 1
)
echo [SUCCESS] Open the generated contact_sheet.jpg and review the camera view.
pause
