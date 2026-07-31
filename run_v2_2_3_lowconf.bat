@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

echo ================================================================
echo V2.2.3 - Low-confidence expansion evaluation (24 frames only)
echo ================================================================
echo.
echo This command does NOT modify manual annotations or candidates.
echo The full 594-frame run remains blocked.
echo.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  echo Use the same virtual environment that passed V2.2.2.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\dataset_manifest.json" (
  echo [ERROR] The V2.2 dataset manifest was not found.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\annotations\ground_truth.json" (
  echo [ERROR] Completed ground truth was not found.
  pause
  exit /b 1
)
if not exist "models\yolo11n.pt" (
  echo [ERROR] models\yolo11n.pt was not found.
  pause
  exit /b 1
)
if not exist "models\yolo11s.pt" (
  echo [ERROR] models\yolo11s.pt was not found.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -c "import torch, cv2, ultralytics; assert torch.cuda.is_available(), 'CUDA is unavailable'; print('Torch:', torch.__version__); print('CUDA:', torch.cuda.get_device_name(0)); print('OpenCV:', cv2.__version__); print('Ultralytics:', ultralytics.__version__)"
if errorlevel 1 (
  echo.
  echo [ERROR] CUDA or a required runtime package is unavailable.
  echo V2.2.3 does not require pandas or pyarrow.
  pause
  exit /b 1
)

echo.
echo [1/2] Checking completed annotation status...
".venv\Scripts\python.exe" v2_2_status.py --dataset "data\v2_2_eval\crossing_v2_2_24f"
if errorlevel 1 (
  echo [ERROR] Dataset status check failed.
  pause
  exit /b 1
)

echo.
echo [2/2] Re-inferring C/D at base confidence 0.10 and evaluating thresholds...
".venv\Scripts\python.exe" run_v2_2_3_lowconf.py ^
  --dataset "data\v2_2_eval\crossing_v2_2_24f" ^
  --model-c "models\yolo11n.pt" ^
  --model-d "models\yolo11s.pt" ^
  --base-confidence 0.10 ^
  --imgsz 1280 ^
  --device 0 ^
  --thresholds 0.10 0.12 0.15 0.18 0.20 0.22 0.25 ^
  --precision-floor 0.90 ^
  --failure-frames 3
if errorlevel 1 (
  echo.
  echo [ERROR] V2.2.3 evaluation failed.
  echo Keep the complete console output. Do not run the 594-frame video.
  pause
  exit /b 1
)

echo.
echo [SUCCESS] V2.2.3 finished.
echo Upload:
echo outputs\v2_2_3_lowconf\...\v2_2_3_lowconf_evaluation_bundle.zip
echo.
echo Do NOT run the full 594-frame video yet.
pause
endlocal
