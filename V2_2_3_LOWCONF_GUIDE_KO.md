# V2.2.3 저신뢰도 확장평가 실행 안내

## 1. 목적

V2.2.3은 이미 완료된 Mixkit 24프레임 수작업 정답을 사용하여 다음 조건을 비교합니다.

```text
C: YOLO11n / imgsz 1280 / base confidence 0.10
D: YOLO11s / imgsz 1280 / base confidence 0.10

평가 threshold:
0.10 / 0.12 / 0.15 / 0.18 / 0.20 / 0.22 / 0.25
```

이번 단계는 **새 주석 작업이 아닙니다.** 기존의 다음 파일은 읽기 전용으로 사용합니다.

```text
data\v2_2_eval\crossing_v2_2_24f\dataset_manifest.json
data\v2_2_eval\crossing_v2_2_24f\candidates.json
data\v2_2_eval\crossing_v2_2_24f\annotations\ground_truth.json
data\v2_2_eval\crossing_v2_2_24f\predictions\C_predictions.json
data\v2_2_eval\crossing_v2_2_24f\predictions\D_predictions.json
```

새 예측과 평가결과는 `outputs\v2_2_3_lowconf` 아래에만 생성됩니다. 전체 594프레임 실행은 계속 보류합니다.

---

## 2. 패치 적용

현재 프로젝트 폴더를 먼저 복사해 백업합니다.

```text
people_counter_roi_v2
→ people_counter_roi_v2_backup_before_v2_2_3
```

`people_counter_roi_v2_2_3_patch.zip`의 **내용물 전체**를 기존 프로젝트 최상위 폴더에 덮어씁니다.

정상 구조:

```text
people_counter_roi_v2
├─ run_v2_2_3_lowconf.py
├─ run_v2_2_3_lowconf.bat
├─ V2_2_3_LOWCONF_GUIDE_KO.md
├─ core
│  └─ v2_2_3_lowconf.py
├─ tests
│  └─ test_v2_2_3_lowconf.py
├─ models
├─ data
└─ .venv
```

다음 항목은 삭제하지 않습니다.

```text
.venv
models\yolo11n.pt
models\yolo11s.pt
data\raw_videos\crossing.mp4
data\v2_2_eval\crossing_v2_2_24f
기존 outputs
```

이번에는 다음 파일을 다시 실행하지 않습니다.

```text
run_v2_2_prepare.bat
run_v2_2_2_rebuild.bat
run_v2_2_annotate.bat
```

---

## 3. 버전과 자동시험 확인

프로젝트 폴더에서 `cmd`를 열고 실행합니다.

```bat
.venv\Scripts\activate.bat
type VERSION
python -m pytest -q
```

정상 결과:

```text
2.2.3
42 passed
```

기존 환경을 그대로 사용하므로 일반적으로 패키지를 다시 설치할 필요가 없습니다. 패키지 오류가 있을 때만 다음을 실행합니다.

```bat
python -m pip install -r requirements-dev.txt
python -m pip check
```

V2.2.3 실행경로는 pandas·pyarrow를 사용하지 않습니다.

---

## 4. 실행

다음 배치파일을 실행합니다.

```bat
run_v2_2_3_lowconf.bat
```

이 명령은 자동으로 다음을 수행합니다.

```text
1. 24프레임 주석 완료 여부 확인
2. CUDA와 RTX GPU 확인
3. C를 base confidence 0.10으로 24프레임 추론
4. D를 base confidence 0.10으로 24프레임 추론
5. 7개 threshold에서 정량평가
6. Precision 0.90 이상 조건만 잠정선정 대상으로 분류
7. MAE·WAPE → Recall·F1 순서로 잠정순위 생성
8. 실패 오버레이와 GPU·추론시간 기록
9. 실행 전후 원본 데이터 SHA-256 비교
10. 업로드용 ZIP 생성
```

실행 중에는 명령 프롬프트를 닫지 않습니다. 24프레임×2개 모델만 처리하므로 전체 영상 분석보다 훨씬 짧지만, 첫 CUDA 초기화와 모델 로딩 때문에 몇 분 정도 걸릴 수 있습니다.

---

## 5. 정상 결과

고유 실험폴더가 생성됩니다.

```text
outputs\v2_2_3_lowconf\<실험 ID>\
```

주요 파일:

```text
predictions\C_base010_predictions.json
predictions\D_base010_predictions.json
prediction_summary.csv
prediction_summary.json

evaluation\evaluation_summary.csv
evaluation\per_frame_metrics.csv
evaluation\condition_metrics.csv
evaluation\sample_type_metrics.csv
evaluation\evaluation_details.json
evaluation\evaluation_report.md
evaluation\failure_overlays\

model_selection.json
model_selection_ranking.csv
model_selection_report.md
source_dataset_immutability.json
experiment_metadata.json
v2_2_3_lowconf_evaluation_bundle.zip
```

`source_dataset_immutability.json`의 핵심값은 다음이어야 합니다.

```json
"unchanged": true
```

이는 기존 정답·후보·예측이 수정되지 않았다는 뜻입니다.

---

## 6. 업로드할 파일

다음 파일 **하나만** 채팅에 업로드합니다.

```text
outputs\v2_2_3_lowconf\<실험 ID>\v2_2_3_lowconf_evaluation_bundle.zip
```

이 번들에는 새 base-0.10 예측, 14개 설정의 평가표, 실패 오버레이, 자동 잠정순위, GPU 기록, 원본 데이터 불변성 감사가 포함됩니다.

---

## 7. 잠정선정 규칙

다음 제약을 먼저 적용합니다.

```text
Precision >= 0.90
```

그 안에서 다음 순서로 정렬합니다.

```text
1. MAE 낮음
2. WAPE 낮음
3. Recall 높음
4. F1 높음
5. FP 적음
```

자동 1위는 **잠정값**입니다. 최종 판정에서는 고밀도 프레임, 광고 트럭 하드 네거티브, 모델별 실패 오버레이를 함께 검토합니다.

잠정 1위가 최저 시험값 `0.10`이면, 이것만으로 0.10이 전역 최적값이라고 단정하지 않습니다. Mixkit에 맞춰 임계값 탐색을 계속 낮추기보다 실제 성수 골목·교내 시험영상에서 새 정답으로 다시 검증합니다.

---

## 8. 오류별 조치

### `Ground truth is not ready`

24개 프레임 중 완료되지 않은 프레임이 있거나 pending 후보가 남은 상태입니다.

```bat
run_v2_2_status.bat
```

정상 조건:

```text
completed: 24
pending_candidate_count: 0
```

### `CUDA is unavailable`

```bat
.venv\Scripts\activate.bat
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT AVAILABLE')"
```

CUDA 지원 PyTorch와 RTX 3070이 정상 인식되어야 합니다.

### 모델 파일을 찾지 못함

```text
models\yolo11n.pt
models\yolo11s.pt
```

두 파일이 모두 있어야 합니다.

### `unexpected changes in the annotated source dataset`

실행 중 다른 프로그램이 정답·후보·기존 예측을 수정했거나 파일이 손상된 경우입니다. 생성된 결과를 사용하지 말고, 백업본과 현재 파일을 비교한 뒤 다시 실행합니다.

### 한글 경로 오류

V2.2.3은 기존 Unicode-safe 이미지 입출력을 사용합니다. 그래도 운영체제 수준 오류가 반복되면 프로젝트를 다음과 같은 짧은 영문 경로에 복사하고 `.venv`를 새로 구성합니다.

```text
C:\lab\people_counter_roi_v2
```

---

## 9. 다음 게이트

결과 번들을 검토하기 전에는 다음을 수행하지 않습니다.

```text
전체 594프레임 실행
Mixkit 결과를 성수 골목 성능으로 일반화
사람/㎡ 산출
혼잡단계 확정
ByteTrack 구현 우선 진행
```

V2.2.3 검토 후 Mixkit 기준선을 하나 선택하고, 공개영상에 더 과적합하지 않은 상태에서 **실제 촬영 후보지의 4K 30fps H.264 시험영상** 단계로 이동합니다.
