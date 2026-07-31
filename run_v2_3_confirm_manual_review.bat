@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
echo Answer yes or no.
set /p FIXED=Was the camera fixed with no zoom/view change? 
set /p GROUND=Are ground boundaries/control features visible? 
set /p ROI=Is the complete intended ROI visible? 
set /p PRIVACY=Will external-share footage be face-blurred? 
python confirm_v2_3_manual_review.py --profile "%PROFILE%" --camera-fixed %FIXED% --ground-boundaries-visible %GROUND% --roi-covered %ROI% --privacy-plan-confirmed %PRIVACY%
if errorlevel 1 (
  echo [ERROR] Manual review recording failed.
  pause
  exit /b 1
)
pause
