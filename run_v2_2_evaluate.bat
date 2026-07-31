@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

echo ================================================================
echo V2.2 STEP 3 - C/D confidence sweep evaluation
echo ================================================================

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\annotations\ground_truth.json" (
  echo [ERROR] Ground truth was not found.
  echo Run run_v2_2_prepare.bat and run_v2_2_annotate.bat first.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" v2_2_status.py --dataset "data\v2_2_eval\crossing_v2_2_24f"
echo.
".venv\Scripts\python.exe" evaluate_v2_2.py --dataset "data\v2_2_eval\crossing_v2_2_24f" --thresholds 0.25 0.30 0.35 0.40
if errorlevel 1 (
  echo.
  echo [ERROR] Evaluation did not run. Most commonly, one or more frames are not completed.
  echo Resume annotation with run_v2_2_annotate.bat.
  pause
  exit /b 1
)

echo.
echo [SUCCESS] Evaluation finished.
echo Upload outputs\v2_2_evaluations\...\evaluation_bundle.zip for review.
pause
endlocal
