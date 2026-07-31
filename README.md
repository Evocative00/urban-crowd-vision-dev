# 도시 보행공간 사람 탐지·ROI 인원계수 시스템 V2.2.3

고정형 CCTV 또는 CCTV와 유사한 상부 사선 영상에서 개인의 얼굴이나 신원을 식별하지 않고 `person` 객체를 탐지하며, 바운딩박스 **하단 중앙점**을 복수 다각형 ROI에 배정해 구역별 인원수를 저장하는 연구용 시스템입니다.

V2.2.3은 완료된 24프레임 수작업 정답을 그대로 보존하면서, C·D 모델을 **base confidence 0.10**으로 다시 추론하고 `0.10/0.12/0.15/0.18/0.20/0.22/0.25`를 비교하는 저신뢰도 확장평가 단계입니다. 기존 후보·주석·base-0.20 예측은 수정하지 않으며, 전체 594프레임 실행은 계속 보류합니다.


## V2.2.2 핵심 승인사항

```text
C·D 후보: 모델 간 IoU 1대1 매칭
같은 모델 탐지: 서로 합치지 않고 독립 후보 유지
Mixkit 정량평가: bottom-center y >= 350
경계 위쪽: 정성적 원거리·고밀도 실패사례
실제 현장: 새 ROI·새 평가구역·새 정답으로 재검증
```

기존 V2.2.1 데이터셋과 저장된 C·D 예측이 있으면 `run_v2_2_2_rebuild.bat`을 실행합니다. GPU 추론은 다시 하지 않습니다.

## V2.2.3 핵심 승인사항

```text
평가 프레임: 완료된 Mixkit 24프레임 그대로 사용
모델 C: YOLO11n / imgsz 1280 / base conf 0.10
모델 D: YOLO11s / imgsz 1280 / base conf 0.10
평가 threshold: 0.10 / 0.12 / 0.15 / 0.18 / 0.20 / 0.22 / 0.25
정량구역: Mixkit 전용 bottom-center y >= 350 유지
선정 제약: Precision >= 0.90
1순위: MAE·WAPE, 2순위: Recall·F1
전체 594프레임: 미승인·실행 보류
```

V2.2.3은 `data/v2_2_eval/crossing_v2_2_24f`를 읽기 전용으로 사용합니다. 새 예측과 평가결과는 `outputs/v2_2_3_lowconf` 아래의 고유 실험폴더에만 저장됩니다.

## 연구 내 V2.2의 위치

```text
검색트렌드·생활인구·생활이동·POI
→ 성수 AOI 및 골목 후보 선정
→ 고정형 4K 30fps H.264 영상 확보
→ 사람 탐지·ROI별 인원계수
→ V2.2 수작업 정답 완료
→ V2.2.3 저신뢰도 확장평가와 Mixkit 기준선 선정  ← 현재 단계
→ 지도·지면좌표 공간보정
→ 밀집도·혼잡 수준
→ ByteTrack 기반 기본 유입·유출
→ 평면도·시계열·영상 시각화
```

현재 24개 Mixkit 프레임은 모델 사전선정용 스트레스 테스트이며, 최종 논문의 **계수 정답 120프레임·박스 정답 40프레임을 대체하지 않습니다.**

---

# 1. V2.2 핵심 기능

## 24개 분산 표본

```text
정규 표본: 0~19초, 1초 간격 20프레임
이벤트 표본: 46, 293, 516, 560번 프레임
합계: 24프레임
```

이벤트 표본에는 광고 트럭 하드 네거티브, 급격한 인원변화, 후반 고밀도 장면이 포함됩니다.

## C·D 주석 후보 생성

```text
C: YOLO11n / imgsz 1280 / base conf 0.20
D: YOLO11s / imgsz 1280 / base conf 0.20
```

두 모델의 예측을 IoU 0.50 이상인 조합 중 높은 IoU부터 **1대1 매칭**합니다. 한 원시 탐지는 정확히 한 후보에만 사용되고, 같은 모델의 미매칭 탐지는 독립 후보로 남습니다. 후보는 정답이 아니며 사람이 검토하기 전에는 평가에 사용되지 않습니다.

## 수작업 정답

- 실제 사람 `person`
- 광고·사진·반사·모니터·마네킹 `hard_negative`
- 판정 불가능한 영역 `ignore`
- 후보 승인·거부
- 미탐 사람박스 수동 추가
- 확대·이동·undo·자동저장
- JSON·계수 CSV·박스 CSV·COCO JSON 동시 저장

## 정량평가

C와 D를 각각 다음 confidence로 평가합니다.

```text
0.25 / 0.30 / 0.35 / 0.40
```

산출 지표:

```text
MAE, RMSE, Signed Bias, WAPE
최대 절대오차, ±1명·±2명 이내 비율
Precision, Recall, F1
TP, FP, FN, 평균 매칭 IoU
광고·사진 하드 네거티브 적중 수
조건별 성능과 실패 오버레이
```

---

# 2. V2.1에서 업그레이드

기존 V2.2.2 프로젝트 폴더를 백업한 뒤 `people_counter_roi_v2_2_3_patch.zip`의 **내용물 전체**를 프로젝트 루트에 덮어씁니다.

다음 항목은 삭제하지 않습니다.

```text
.venv
data\raw_videos\crossing.mp4
models\yolo11n.pt
models\yolo11s.pt
기존 outputs
```

V2.2.3 실행은 `V2_2_3_LOWCONF_GUIDE_KO.md`를 따릅니다. 아직 수작업 주석을 완료하지 않은 환경은 먼저 `V2_2_2_APPLY_AND_ANNOTATE_KO.md` 절차를 끝내야 합니다.

가상환경 활성화와 검증:

```bat
.venv\Scripts\activate.bat
python -m pip install -r requirements-dev.txt
python -m pip check
python -m compileall .
python -m pytest -q
```

정상 기준:

```text
42 passed
```

V2.2 실행경로는 pandas·pyarrow를 사용하지 않으므로, 이전에 발생했던 `WinError 6714` 때문에 pandas를 다시 설치할 필요가 없습니다.

---

# 3. V2.2.3 저신뢰도 확장평가

수작업 주석이 24/24 완료된 상태에서 다음 파일을 실행합니다.

```bat
run_v2_2_3_lowconf.bat
```

이 명령은 다음을 자동 수행합니다.

```text
완료된 정답·표본영상 검증
→ C·D를 base confidence 0.10으로 24프레임 재추론
→ 0.10~0.25의 승인된 7개 threshold 평가
→ Precision 0.90 제약 기반 잠정순위 생성
→ 실패 오버레이·정량표·GPU 메타데이터 저장
→ 원본 정답·후보·기존 예측의 SHA-256 불변성 확인
→ 업로드용 ZIP 생성
```

생성 위치:

```text
outputs\v2_2_3_lowconf\<고유 실험 ID>\
├─ predictions\
├─ evaluation\
├─ prediction_summary.csv
├─ model_selection.json
├─ model_selection_ranking.csv
├─ model_selection_report.md
├─ source_dataset_immutability.json
├─ experiment_metadata.json
└─ v2_2_3_lowconf_evaluation_bundle.zip
```

다음 검토 게이트에는 아래 파일 하나만 업로드합니다.

```text
v2_2_3_lowconf_evaluation_bundle.zip
```

V2.2.3은 후보나 수작업 정답을 다시 만들지 않습니다. `run_v2_2_prepare.bat`, `run_v2_2_2_rebuild.bat`, `run_v2_2_annotate.bat`을 다시 실행하지 않습니다.

---

# 4. V2.2.2 기존 워크플로 참고

## 기존 준비 데이터가 있는 경우 — 후보 재구축

```bat
run_v2_2_2_rebuild.bat
```

저장된 C·D 예측을 재사용하며 기존 후보·빈 정답은 자동 백업합니다. 자세한 내용은 `V2_2_2_APPLY_AND_ANNOTATE_KO.md`를 참고합니다.


## STEP 1 — 24개 프레임과 후보 생성

프로젝트 루트에서 실행합니다.

```bat
run_v2_2_prepare.bat
```

필수 파일:

```text
data\raw_videos\crossing.mp4
models\yolo11n.pt
models\yolo11s.pt
config\v2_2_crossing_sample_plan.json
```

자동 확인:

- `.venv` 존재
- CUDA 사용 가능
- RTX GPU 이름
- OpenCV·Ultralytics import
- 원본 영상과 모델 존재

자동 생성:

```text
data\v2_2_eval\crossing_v2_2_24f\
├─ frames\
│  ├─ frame_0000.jpg
│  └─ ... 24개
├─ predictions\
│  ├─ C_predictions.json
│  └─ D_predictions.json
├─ annotations\
│  ├─ ground_truth.json
│  ├─ ground_truth_counts.csv
│  ├─ ground_truth_boxes.csv
│  ├─ ground_truth_coco.json
│  └─ annotation_quality.json
├─ candidate_previews\
├─ candidates.json
├─ candidate_summary.csv
├─ preparation_summary.json
├─ preparation_bundle.zip
├─ dataset_manifest.json
└─ sample_contact_sheet.jpg
```

V2.2.2 후보 병합과 Mixkit 전용 평가구역은 승인되었습니다. 기존 V2.2.1 데이터셋을 사용하는 경우 다음을 먼저 실행합니다.

```bat
run_v2_2_2_rebuild.bat
```

그 후 `candidate_audit.json`이 `valid=true`인지 확인하고 수작업 주석을 시작합니다.

`run_v2_2_prepare.bat`을 다시 실행하면 기존 예측과 정답을 보존하고 가능한 결과를 재사용합니다. `--force`는 데이터셋을 삭제하므로 수작업 정답이 생긴 후에는 사용하지 않습니다.

## STEP 2 — 수작업 주석

```bat
run_v2_2_annotate.bat
```

핵심 조작:

| 조작 | 기능 |
|---|---|
| 왼쪽 클릭 | 박스 선택 |
| 오른쪽 클릭 | 빠른 hard-negative 지정 |
| 휠 | 확대·축소 |
| 가운데 드래그 | 확대화면 이동 |
| `1/P` | 실제 사람 |
| `2/H` | 광고·사진 등 하드 네거티브 |
| `3/I` | ignore |
| `0/X/R` | 후보 거부·주석 삭제 |
| `A` | 누락된 실제 사람 추가 |
| `G` | 하드 네거티브 추가 |
| `J` | ignore 영역 추가 |
| `C` | 현재 프레임 완료 |
| `N/B` | 다음·이전 프레임 |
| `K` | 다음 미완료 프레임 |
| `U` | undo |
| `S` | 저장 |
| `Q` | 저장 후 종료 |

주황색 경계 아래의 모든 **노란 후보**를 `person`, `hard_negative`, `ignore`, `reject` 중 하나로 처리해야 프레임 완료가 가능합니다. 경계 위의 회색 정성후보는 완료조건에 포함되지 않습니다. 후보에 없는 평가구역 내 실제 사람은 반드시 `A`로 추가해야 합니다.

상세 기준은 `V2_2_ANNOTATION_GUIDE.md`를 읽습니다.

## STEP 3 — 진행상태 확인

```bat
run_v2_2_status.bat
```

평가 전 정상 조건:

```text
completed: 24
pending_candidate_count: 0
```

## STEP 4 — C·D confidence 평가

```bat
run_v2_2_evaluate.bat
```

미완료 프레임이 있으면 평가가 중단되고 해당 프레임을 다시 주석하도록 안내합니다.

결과:

```text
outputs\v2_2_evaluations\<고유 ID>\
├─ evaluation_summary.csv
├─ per_frame_metrics.csv
├─ condition_metrics.csv
├─ evaluation_details.json
├─ evaluation_metadata.json
├─ evaluation_report.md
├─ failure_overlays\
└─ evaluation_bundle.zip
```

채팅에 업로드할 파일:

```text
evaluation_bundle.zip
```

자세한 평가 정의는 `V2_2_EVALUATION_PROTOCOL.md`를 읽습니다.

---

# 5. 주석 데이터 원칙

## 실제 사람

- 실제 영상 공간에 존재하는 사람만 포함합니다.
- 부분 가림이 있어도 한 사람임을 확인할 수 있으면 포함합니다.
- 원거리에서 머리·상체만 보이면 보이는 범위를 박스로 지정합니다.
- 서로 겹친 사람은 가능한 한 개인별 박스로 분리합니다.

## 하드 네거티브

다음을 실제 사람에서 분리합니다.

```text
광고 트럭·포스터에 인쇄된 사람
모니터·전광판 영상 속 사람
거울·유리 반사상
마네킹·조형물·인형
```

하드 네거티브는 삭제하지 않고 명시적으로 표시해야 광고·사진 오탐을 별도 평가할 수 있습니다.

## Ignore

판정이 불가능한 모호한 영역에만 최소한으로 사용합니다. 시스템 성능을 좋게 보이게 하기 위해 사용하지 않습니다.

---

# 6. 평가 해석 원칙

- 탐지 수가 많다고 정확한 모델은 아닙니다.
- MAE가 낮아도 하드 네거티브 FP가 많으면 최종 설정으로 선택하지 않습니다.
- Signed Bias가 지속적으로 음수이면 과소계수 경향입니다.
- Recall과 Precision, 실패 오버레이를 함께 봅니다.
- 24개 표본 결과는 Mixkit 영상에 대한 사전선정 결과일 뿐 성수 골목의 정확도를 보장하지 않습니다.
- V2.2 평가 후에도 전체 594프레임 실행은 별도 검토·승인을 거칩니다.

보고서의 자동 순위는 다음 정렬을 사용하지만 최종선택이 아닙니다.

```text
MAE 오름차순
→ F1 내림차순
→ Recall 내림차순
→ FP 오름차순
```

---

# 7. 개인정보 보호

- 얼굴인식과 개인 신원식별을 하지 않습니다.
- 탐지·추적 ID는 영상 내부의 단기 객체 구분에만 사용합니다.
- 직접 촬영 원본과 정답 프레임은 내부 저장소에 제한합니다.
- 외부 공유용 결과영상과 그림에는 얼굴 블러를 적용합니다.
- 직접 촬영자료의 평가 ZIP을 외부로 보낼 때 실패 이미지 제외 옵션을 사용합니다.

```bat
python evaluate_v2_2.py --exclude-review-images-from-bundle
```

현재 Mixkit 공개영상의 출처·라이선스 화면도 연구기록에 보존합니다.

---

# 8. 기존 ROI 영상분석 기능

V2.2는 V2.1의 다음 기능을 그대로 포함합니다.

- YOLO11n/s 사람 탐지
- 복수 다각형 ROI
- 하단 중앙점 기준 ROI 배정
- 전체·ROI별·ROI 외부 순간 인원수
- 전체 Stable Total 분리
- 프레임 CSV·객체 CSV·실행 JSON
- GPU·VRAM·온도·추론 P50·P95
- H.264 `yuv420p + faststart` 발표영상
- CLI와 Streamlit
- A–D 60프레임 비교실험

단일 분석 예시:

```bat
python run_demo.py ^
  --input data\raw_videos\crossing.mp4 ^
  --roi-config config\roi_crossing_example.json ^
  --model models\yolo11n.pt ^
  --imgsz 1280 ^
  --conf 0.35 ^
  --device 0 ^
  --max-frames 60 ^
  --presentation-h264
```

Streamlit:

```bat
streamlit run app_streamlit.py
```

ROI 작성:

```bat
python create_roi.py ^
  --input data\raw_videos\crossing.mp4 ^
  --output config\roi_config.json ^
  --preview config\roi_preview.jpg ^
  --names "North Waiting,Central Crossing,South Foreground"
```

ROI는 사람의 몸통이 아니라 **발이 놓이는 실제 지면 경계**를 따라 작성합니다.

---

# 9. 촬영 표준

최종 직접 촬영 기본값:

```text
장비: iPhone 14 Pro Max 후면 메인카메라 1×
해상도: 4K
프레임률: 30fps
포맷: H.264
색상: SDR, HDR 비활성화
모드: 일반 비디오
고정: 삼각대 또는 단단한 거치
금지: 촬영 중 줌·화각 변경, 디지털 줌, 손촬영 이동, 시네마틱·액션·슬로모션
```

촬영 전 확인:

- 분석 ROI 전체가 한 화면에 포함되는가
- 가장 먼 사람의 크기가 지나치게 작지 않은가
- 사람의 발 위치가 보이는가
- 영상과 지도에서 공통으로 식별되는 지면점 4개 이상이 있는가
- 카메라가 촬영 내내 흔들리지 않는가

---

# 10. 공간밀도 등급

| 등급 | 확보자료 | 허용 표현 |
|---|---|---|
| A | 실제 측정거리·검증점 | 실제 사람/㎡ |
| B | 신뢰 가능한 지도·항공영상과 공통 지면점 | 지도 기반 추정 사람/㎡ |
| C | 대략적 지도면적만 확보 | 상대밀집도·ROI별 인원수 |
| D | 공간보정 불가능 | 영상 ROI 내 탐지 인원수 |

성수 골목은 B등급을 목표로 하되, 검증 가능한 공통 지면점을 확보하지 못하면 C등급으로 낮춥니다. 호모그래피 전에는 사람/㎡를 사용하지 않습니다.

---

# 11. 현재 제외된 기능

V2.2에는 아직 다음이 포함되지 않습니다.

```text
호모그래피와 지면좌표
실제 사람/㎡
혼잡단계와 지속시간
ByteTrack 유입·유출
체류시간
평면도·히트맵
자체 데이터 파인튜닝
30FPS 전체 실시간 처리
```

개발 순서:

```text
V2.2 정답·모델선정
→ 촬영후보지 사전검토
→ 4K 30fps 시험촬영
→ 최종 120/40 정답
→ 공간보정·밀집도
→ ByteTrack 기본 유입·유출
→ 평면도·시계열 시각화
```

---

# 12. 파일 안내

| 파일 | 용도 |
|---|---|
| `V2_2_ANNOTATION_GUIDE.md` | 사람·하드 네거티브·ignore 주석기준 |
| `V2_2_EVALUATION_PROTOCOL.md` | 지표·매칭·최종선정 원칙 |
| `V2_2_3_LOWCONF_GUIDE_KO.md` | 저신뢰도 확장평가 적용·실행·업로드 절차 |
| `CHANGELOG_V2_2_3.md` | V2.2.3 변경내용 |
| `VALIDATION_REPORT_V2_2_3.md` | V2.2.3 제작환경 검증결과 |
| `run_v2_2_3_lowconf.py` | base 0.10 재추론·7개 threshold 평가·번들 생성 |
| `run_v2_2_3_lowconf.bat` | Windows 원클릭 실행 |
| `DATA_DICTIONARY_V2_2.md` | JSON·CSV 필드 정의 |
| `UPGRADE_FROM_V2_1.md` | 패치 적용 절차 |
| `CHANGELOG_V2_2.md` | V2.2 변경내용 |
| `VALIDATION_REPORT_V2_2.md` | V2.2 제작환경 검증결과 |
| `VALIDATION_REPORT_V2_2_2.md` | 1대1 병합·Mixkit 평가구역·실데이터 재구축 검증결과 |
| `config/v2_2_crossing_sample_plan.json` | 24개 표본계획 |
| `prepare_v2_2_dataset.py` | 프레임 추출·C/D 후보생성 |
| `annotate_v2_2.py` | 수작업 주석 GUI |
| `evaluate_v2_2.py` | confidence 정량평가 |
| `v2_2_status.py` | 주석 진행상태 확인 |

---

# V2.3 현장 시험촬영·장소별 프로파일

V2.3은 Mixkit 기준선을 실제 현장에 그대로 강제하지 않고, 촬영장소마다 독립 프로파일을 생성한다.

주요 도구:

```text
run_v2_3_mixkit_stress.bat       전체 594프레임 스트레스·데모 1회 실행
run_v2_3_init_site.bat           장소 프로파일 생성
run_v2_3_video_qc.bat            4K/30/H.264 시험영상 자동검사
run_v2_3_confirm_manual_review.bat  카메라 고정·ROI·개인정보 수동 확인
run_v2_3_person_scale.bat        가장 먼 사람의 영상상 크기 확인
run_v2_3_site_roi.bat            장소별 다각형 ROI 생성
run_v2_3_control_points.bat      영상–지도 공통 기준점 등록
run_v2_3_map_scale.bat           지도 축척 등록
run_v2_3_site_status.bat         장소별 준비상태·공간등급 확인
```

상세 절차는 `V2_3_FIELD_TRIAL_GUIDE_KO.md`를 따른다.
