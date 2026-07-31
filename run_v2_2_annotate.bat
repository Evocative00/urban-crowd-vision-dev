@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul

echo ================================================================
echo V2.2 STEP 2 - Human ground-truth review
echo ================================================================

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] .venv was not found.
  pause
  exit /b 1
)
if not exist "data\v2_2_eval\crossing_v2_2_24f\dataset_manifest.json" (
  echo [ERROR] V2.2 dataset was not found.
  echo Run run_v2_2_prepare.bat first.
  pause
  exit /b 1
)


".venv\Scripts\python.exe" -c "import json, pathlib; d=pathlib.Path(r'data\v2_2_eval\crossing_v2_2_24f'); c=json.loads((d/'candidates.json').read_text(encoding='utf-8')); m=json.loads((d/'dataset_manifest.json').read_text(encoding='utf-8')); assert c.get('matching_algorithm')=='cross_model_greedy_iou_one_to_one_v1', 'Run run_v2_2_2_rebuild.bat first'; assert c.get('audit',{}).get('valid') is True, 'Candidate audit is invalid'; assert m.get('evaluation_zone',{}).get('zone_id')=='mixkit_lower_y350_preliminary_v1', 'Mixkit evaluation zone is missing'; print('V2.2.2 preflight OK')"
if errorlevel 1 (
  echo [ERROR] V2.2.2 candidate/scope preflight failed.
  echo Run run_v2_2_2_rebuild.bat before annotation.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" annotate_v2_2.py --dataset "data\v2_2_eval\crossing_v2_2_24f"
if errorlevel 1 (
  echo [ERROR] Annotation tool exited with an error. Existing JSON is preserved.
  pause
  exit /b 1
)

echo.
".venv\Scripts\python.exe" v2_2_status.py --dataset "data\v2_2_eval\crossing_v2_2_24f"
pause
endlocal
