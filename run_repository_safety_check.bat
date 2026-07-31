@echo off
setlocal
cd /d "%~dp0"
python tools\check_repository_safety.py
if errorlevel 1 (
  echo.
  echo [STOP] Do not commit until the listed files are removed.
  pause
  exit /b 1
)
echo.
echo [OK] Repository is ready for Git review.
pause
