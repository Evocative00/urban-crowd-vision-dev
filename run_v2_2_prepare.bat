@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

echo ================================================================
echo V2.2.2 STEP 1 - Prepare 24 frames and one-to-one C/D candidates
echo ================================================================

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  echo Activate or create the project virtual environment first.
  pause
  exit /b 1
)
if not exist "data\raw_videos\crossing.mp4" (
  echo [ERROR] data\raw_videos\crossing.mp4 was not found.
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

".venv\Scripts\python.exe" -c "import torch, cv2, ultralytics; assert torch.cuda.is_available(), 'CUDA is unavailable'; print('Python OK'); print('Torch:', torch.__version__); print('CUDA:', torch.cuda.get_device_name(0)); print('OpenCV:', cv2.__version__); print('Ultralytics:', ultralytics.__version__)"
if errorlevel 1 (
  echo [ERROR] CUDA or a required runtime package is unavailable.
  echo Do not reinstall pandas or pyarrow for this error; V2.2 does not import them.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" prepare_v2_2_dataset.py --device 0 --candidate-conf 0.20 --imgsz 1280
if errorlevel 1 (
  echo [ERROR] V2.2 dataset preparation failed. Keep the complete console output.
  pause
  exit /b 1
)

echo.
echo [SUCCESS] Dataset preparation finished.
echo Candidate audit and Mixkit-only y^>=350 scope are included.
echo Next: run_v2_2_annotate.bat
pause
endlocal
