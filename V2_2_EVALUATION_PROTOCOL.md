# V2.2 C·D Confidence 정량평가 프로토콜

## 1. 평가 목적

V2.1 비교에서 입력 크기 1280이 640·960보다 원거리 보행자 검출에 유리했고, YOLO11n과 YOLO11s는 장면별로 서로 다른 특성을 보였습니다. V2.2는 수작업 정답을 사용해 다음 8개 조합을 평가합니다.

| 모델 | 입력 크기 | Confidence |
|---|---:|---|
| C: YOLO11n | 1280 | 0.25 / 0.30 / 0.35 / 0.40 |
| D: YOLO11s | 1280 | 0.25 / 0.30 / 0.35 / 0.40 |

## 2. 평가 데이터

```text
정규 표본: 0~19초를 1초 간격으로 추출한 20프레임
이벤트 표본: 46, 293, 516, 560번 프레임
합계: 24프레임
```

이 데이터는 Mixkit 공개 교차로 영상의 사전선정용 스트레스 테스트입니다. 최종 논문에서는 성수 골목, 정량검증 장소, 공개 스트레스 영상에 걸쳐 계수 정답 120프레임과 박스 정답 40프레임을 별도로 구축합니다.

## 3. 추론 재사용 원칙

`run_v2_2_prepare.bat`은 C와 D를 각각 `conf=0.20`으로 한 번 실행해 원시 예측을 저장합니다. 평가는 이 예측에서 0.25·0.30·0.35·0.40 이상만 필터링합니다.

장점:

- confidence별 반복 추론에 따른 시간 낭비 방지
- 모든 threshold가 같은 원시 추론결과를 사용
- 모델·영상·프레임·입력크기 조건 고정

저장된 base confidence보다 낮은 threshold는 평가할 수 없습니다.

## 4. 매칭 기준

### 실제 사람

예측박스와 `person` 정답박스의 IoU가 0.50 이상이면 후보쌍으로 두고, IoU가 큰 순서로 1대1 매칭합니다.

```text
TP: 정답 사람과 1대1 매칭된 예측
FP: 어떤 정답 사람과도 매칭되지 않은 예측
FN: 어떤 예측과도 매칭되지 않은 정답 사람
```

### Ignore

예측박스 중심이 ignore 박스 안에 있거나 IoU가 0.50 이상이면 해당 예측은 평가에서 제외합니다. Ignore를 과도하게 사용하면 안 됩니다.

### Hard negative

매칭되지 않은 예측이 하드 네거티브 박스와 IoU 0.30 이상이거나 중심이 박스 내부에 있으면 `hard_negative_hit`로 별도 집계합니다. 이 예측은 여전히 FP입니다.

## 5. 계수 지표

```text
MAE = mean(|예측 인원 - 실제 인원|)
RMSE = sqrt(mean((예측 인원 - 실제 인원)^2))
Signed Bias = mean(예측 인원 - 실제 인원)
WAPE = sum(|오차|) / sum(실제 인원) × 100
최대 절대오차
±1명 이내 비율
±2명 이내 비율
```

Signed Bias가 음수이면 전반적인 과소계수, 양수이면 과대계수 경향입니다.

## 6. 탐지 지표

```text
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
F1 = 2 × Precision × Recall / (Precision + Recall)
평균 매칭 IoU
Hard-negative hit 수
Ignore 처리 예측 수
```

## 7. 최종 설정 선정 원칙

자동 순위만으로 설정을 선택하지 않습니다. 다음 순서로 판단합니다.

1. MAE·RMSE가 낮은지 확인합니다.
2. Signed Bias가 지속적인 과소계수를 보이지 않는지 확인합니다.
3. Recall이 충분한지 확인합니다.
4. 광고·사진 하드 네거티브 적중이 과도하지 않은지 확인합니다.
5. 실패 오버레이에서 원거리·가림·고밀도 조건을 확인합니다.
6. C와 D의 처리속도 차이를 V2.1 GPU 결과와 함께 검토합니다.
7. 필요하면 후보 2개에 한해 추가 confidence 구간을 세분화합니다.

V2.2 보고서의 순위는 다음 정렬로 검토 편의를 제공할 뿐입니다.

```text
MAE 오름차순
→ F1 내림차순
→ Recall 내림차순
→ FP 오름차순
```

## 8. 실행

24개 프레임을 모두 완료한 뒤 실행합니다.

```bat
run_v2_2_evaluate.bat
```

생성 결과:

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

채팅에 다시 업로드할 파일:

```text
evaluation_bundle.zip
```

## 9. 승인 게이트

V2.2 결과를 검토한 뒤에만 다음을 결정합니다.

- C 또는 D 최종 후보
- 최종 confidence
- 현재 Mixkit 전체 594프레임 실행 여부
- 성수 골목 시험촬영에 적용할 초기 추론설정

전체 594프레임 실행은 V2.2 평가 전까지 계속 보류합니다.


---

# V2.2.2 평가범위 보정

## Mixkit 정량평가 구역

```text
anchor: bottom_center
rule: y >= 350 source-image pixels
scope: Mixkit preliminary model selection only
outside: qualitative failure analysis
```

예측과 정답은 동일한 구역 규칙으로 필터링한다. 경계 밖 예측은 FP로 계산하지 않고 `out_of_scope_prediction_count`로 별도 기록한다.

## 표본구분 보고

전체 24프레임 지표와 함께 다음 결과를 별도로 저장한다.

- `regular_1s`: 정규 20프레임
- `event`: 이벤트 4프레임

출력 파일은 `sample_type_metrics.csv`다.

이 경계와 결과는 성수 골목 또는 교내 검증장소의 성능으로 일반화하지 않는다.

---

# V2.2.3 저신뢰도 확장평가

## 승인 배경

기존 base-0.20 예측을 이용한 추가 계산에서 `YOLO11n / 1280 / conf 0.20`이 0.25보다 낮은 MAE와 높은 Recall·F1을 보였고, 최적값이 기존 평가범위의 하단에 위치했습니다. 따라서 수작업 정답을 다시 만들지 않고 C·D를 base confidence 0.10으로 재추론합니다.

## 평가조건

| 모델 | 입력 크기 | Base confidence | 평가 threshold |
|---|---:|---:|---|
| C: YOLO11n | 1280 | 0.10 | 0.10 / 0.12 / 0.15 / 0.18 / 0.20 / 0.22 / 0.25 |
| D: YOLO11s | 1280 | 0.10 | 0.10 / 0.12 / 0.15 / 0.18 / 0.20 / 0.22 / 0.25 |

## 데이터 보존

다음 데이터는 수정하지 않습니다.

```text
수작업 ground_truth
candidates.json
기존 C/D base-0.20 predictions
24개 표본 프레임
Mixkit 전용 y>=350 평가구역
```

새 예측과 결과는 `outputs/v2_2_3_lowconf/<고유 ID>`에 저장합니다. 실행 전후 핵심 원본 파일의 SHA-256이 다르면 결과를 성공으로 확정하지 않습니다.

## 잠정선정 제약과 순위

```text
필수 제약: Precision >= 0.90
1순위: MAE 오름차순, WAPE 오름차순
2순위: Recall 내림차순, F1 내림차순
보조: FP 오름차순
```

고정된 정답 총인원에서는 MAE와 WAPE의 순위가 사실상 같을 수 있지만, 두 지표를 모두 보고합니다.

자동 1위는 잠정값이며, 다음을 함께 검토합니다.

- 광고 트럭 하드 네거티브
- 고밀도 프레임의 FN
- 정규 20프레임과 이벤트 4프레임의 차이
- 모델 C와 D의 실패 오버레이
- 0.10이 최저 시험경계인지 여부

잠정 1위가 0.10이면 더 낮은 confidence를 자동으로 반복 탐색하지 않습니다. Mixkit에 과적합하기보다 실제 촬영구도에서 새 정답으로 다시 검증합니다.

## 실행과 업로드

```bat
run_v2_2_3_lowconf.bat
```

업로드 파일:

```text
outputs\v2_2_3_lowconf\<고유 ID>\v2_2_3_lowconf_evaluation_bundle.zip
```

전체 594프레임 실행은 V2.2.3 결과 검토 전까지 계속 보류합니다.
