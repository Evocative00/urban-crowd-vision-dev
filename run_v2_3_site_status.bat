@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
set /p PROFILE=site_profile.json full path (drag and drop): 
set "PROFILE=%PROFILE:"=%"
python v2_3_site_status.py --profile "%PROFILE%"
pause
