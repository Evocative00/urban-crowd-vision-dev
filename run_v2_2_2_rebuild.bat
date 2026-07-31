@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

echo ================================================================
echo V2.2.2 - Rebuild C/D candidates and Mixkit evaluation scope
echo ================================================================

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\dataset_manifest.json" (
  echo [ERROR] Prepared V2.2 dataset was not found.
  echo Run run_v2_2_prepare.bat first.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\predictions\C_predictions.json" (
  echo [ERROR] Stored C predictions were not found.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\predictions\D_predictions.json" (
  echo [ERROR] Stored D predictions were not found.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" rebuild_v2_2_2_candidates.py
if errorlevel 1 (
  echo [ERROR] V2.2.2 rebuild failed. Existing files were backed up when possible.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -c "import json, pathlib; d=pathlib.Path(r'data\v2_2_eval\crossing_v2_2_24f'); c=json.loads((d/'candidates.json').read_text(encoding='utf-8')); m=json.loads((d/'dataset_manifest.json').read_text(encoding='utf-8')); assert c.get('matching_algorithm')=='cross_model_greedy_iou_one_to_one_v1'; assert m.get('evaluation_zone',{}).get('min_y')==350.0; assert c.get('audit',{}).get('valid') is True; print('Candidate audit OK'); print('Review candidates:', c['audit']['review_candidate_count']); print('Qualitative-only candidates:', c['audit']['out_of_scope_candidate_count'])"
if errorlevel 1 (
  echo [ERROR] V2.2.2 post-rebuild audit failed.
  pause
  exit /b 1
)

echo.
echo [SUCCESS] V2.2.2 rebuild completed without GPU re-inference.
echo Next: run_v2_2_annotate.bat
pause
endlocal
