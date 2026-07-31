# V2.2.3 변경사항

## 목적

완료된 Mixkit 24프레임 수작업 정답을 보존한 채, C·D 모델을 base confidence 0.10으로 재추론하고 0.10~0.25 구간을 확장평가합니다.

## 추가

- `run_v2_2_3_lowconf.py`
  - 완료된 24프레임 데이터 사전검증
  - C·D base-0.10 재추론
  - `0.10/0.12/0.15/0.18/0.20/0.22/0.25` 평가
  - 고유 실험폴더 생성
  - 업로드용 통합번들 생성
- `core/v2_2_3_lowconf.py`
  - Unicode-safe 표본 프레임 추론
  - 추론 평균·P50·P95와 GPU 텔레메트리
  - Precision 0.90 제약 기반 잠정순위
  - 원본 데이터 SHA-256 불변성 감사
- `run_v2_2_3_lowconf.bat`
  - Windows CUDA·파일·정답 상태 사전검사
- `model_selection.json/csv/md`
  - 자동 잠정순위와 최저 임계값 경계 경고
- `prediction_summary.json/csv`
  - 모델별 탐지 수·시간·GPU·체크섬
- `source_dataset_immutability.json`
  - 정답·후보·기존 예측이 실행 전후 동일한지 확인

## 안전성

- `data/v2_2_eval/crossing_v2_2_24f`를 읽기 전용으로 취급합니다.
- 새 예측을 기존 `predictions/C_predictions.json`, `D_predictions.json`에 덮어쓰지 않습니다.
- 후보를 재생성하지 않습니다.
- 수작업 정답을 수정하지 않습니다.
- 전체 594프레임 실행 승인을 부여하지 않습니다.

## 선정 규칙

```text
제약: Precision >= 0.90
1순위: MAE·WAPE
2순위: Recall·F1
보조: FP
```

자동 1위는 Mixkit 24프레임에 대한 잠정값이며, 실패 오버레이를 검토한 뒤 확정합니다.
