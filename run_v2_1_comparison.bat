@echo off
setlocal
cd /d "%~dp0"

rem V2.1 hotfix: the A-D comparison does not require pandas or pyarrow.
rem The original preflight imported pandas, which can fail inside pyarrow on
rem some Windows/NTFS states with WinError 6714 before the comparison starts.

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv\Scripts\python.exe not found.
  echo Place this file in the people_counter_roi_v2 project root.
  pause
  exit /b 1
)

if not exist "data\raw_videos\crossing.mp4" (
  echo [ERROR] data\raw_videos\crossing.mp4 not found.
  pause
  exit /b 1
)

if not exist "models\yolo11n.pt" (
  echo [ERROR] models\yolo11n.pt not found.
  pause
  exit /b 1
)

if not exist "models\yolo11s.pt" (
  echo [ERROR] models\yolo11s.pt not found.
  pause
  exit /b 1
)

call ".venv\Scripts\activate.bat"
set "PYTHONNOUSERSITE=1"

python -c "import torch, ultralytics, cv2, pynvml, imageio_ffmpeg; assert torch.cuda.is_available(), 'CUDA is not available'; print('Python OK'); print('CUDA:', torch.cuda.get_device_name(0)); print('Torch:', torch.__version__); print('Ultralytics:', ultralytics.__version__); print('OpenCV:', cv2.__version__)"
if errorlevel 1 (
  echo.
  echo [ERROR] Core packages or CUDA are not ready.
  echo This check intentionally does not import pandas or pyarrow.
  pause
  exit /b 1
)

python run_comparison.py ^
  --input data\raw_videos\crossing.mp4 ^
  --roi-config config\roi_crossing_example.json ^
  --device 0 ^
  --frames 60 ^
  --conf 0.35

if errorlevel 1 (
  echo.
  echo [ERROR] Comparison run failed. Review the traceback above.
  pause
  exit /b 1
)

echo.
echo Comparison finished successfully.
echo Upload: outputs\comparisons\^<comparison_id^>\comparison_bundle.zip
pause
endlocal
