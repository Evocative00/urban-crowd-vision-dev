@echo off
setlocal EnableExtensions
cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
echo ==============================================================
echo V2.3 Site Profile Initialization
echo ==============================================================
set /p SITE_ID=Site ID (ASCII, e.g. seongsu_alley_01): 
set /p SITE_NAME=Site name: 
set /p ROLE=Role [seongsu_alley/quantitative_validation/other] (default seongsu_alley): 
if "%ROLE%"=="" set "ROLE=seongsu_alley"
set /p VIDEO=Trial video full path (drag and drop is allowed): 
set "VIDEO=%VIDEO:"=%"
set /p AOI=AOI name (default Seongsu): 
if "%AOI%"=="" set "AOI=Seongsu"
set /p GRADE=Target spatial grade [A/B/C/D] (default B): 
if "%GRADE%"=="" set "GRADE=B"
python init_v2_3_site.py --site-id "%SITE_ID%" --site-name "%SITE_NAME%" --role "%ROLE%" --video "%VIDEO%" --aoi "%AOI%" --target-grade "%GRADE%"
if errorlevel 1 (
  echo [ERROR] Site initialization failed.
  pause
  exit /b 1
)
echo [SUCCESS] Site profile created under data\sites\%SITE_ID%.
pause
