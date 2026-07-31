# V2.1 → V2.2 업그레이드

## 권장 방식

1. 기존 프로젝트 폴더를 백업합니다.
2. `people_counter_roi_v2_2_patch.zip`의 **내용물**을 기존 프로젝트 루트에 덮어씁니다.
3. `.venv`, `data/raw_videos/crossing.mp4`, 기존 `outputs`와 모델은 그대로 유지합니다.
4. 개발용 요구사항을 확인하고 자동시험을 실행합니다.

```bat
.venv\Scripts\activate.bat
python -m pip install -r requirements-dev.txt
python -m pip check
python -m compileall .
python -m pytest -q
```

정상 기준:

```text
29 passed
```

## V2.2 실행 순서

```text
run_v2_2_prepare.bat
→ run_v2_2_annotate.bat
→ run_v2_2_status.bat
→ run_v2_2_evaluate.bat
```

## 보존되는 기존 기능

- V2.1 A–D 비교실험
- CLI·Streamlit 분석
- 복수 ROI 인원계수
- GPU·성능 계측
- H.264 발표영상
- 기존 결과폴더

## 주의

`prepare_v2_2_dataset.py --force`는 기존 V2.2 데이터셋 폴더를 삭제합니다. 수작업 정답이 있으면 먼저 백업하지 않는 한 사용하지 마십시오.
