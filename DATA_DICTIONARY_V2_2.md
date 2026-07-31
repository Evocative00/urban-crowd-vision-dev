# V2.2 데이터 사전

## dataset_manifest.json

| 필드 | 의미 |
|---|---|
| `dataset_id` | 데이터셋 고유 이름 |
| `video.sha256` | 원본 영상 무결성 해시 |
| `video.fps/width/height/frame_count` | 원본 영상 메타데이터 |
| `sample_plan` | 24개 표본 선정계획 |
| `frames` | 추출 프레임 경로·시간·태그·이유 |
| `prediction_sets` | C·D 예측파일과 모델설정 |
| `candidate_union` | 합집합 후보파일·병합 IoU·후보 수 |

## predictions/C_predictions.json, D_predictions.json

| 필드 | 의미 |
|---|---|
| `base_confidence` | 원시 예측 생성 threshold, 기본 0.20 |
| `model_info` | 모델 해시·입력크기·GPU·버전 |
| `frames[].detections[]` | 프레임별 원시 예측박스와 confidence |
| `bbox_xyxy` | 원본 이미지 픽셀 좌표 `[x1,y1,x2,y2]` |

## candidates.json

C와 D 예측을 IoU 0.50 기준으로 중복제거한 주석 보조파일입니다. 후보는 정답이 아닙니다.

| 필드 | 의미 |
|---|---|
| `candidate_id` | 프레임 내 후보 고유 ID |
| `bbox_xyxy` | 가장 confidence가 높은 대표박스 |
| `model_labels` | 후보를 제시한 모델 C·D |
| `sources` | 모델별 원본 박스·confidence |

## annotations/ground_truth.json

| 필드 | 의미 |
|---|---|
| `review_status` | `not_started`, `in_progress`, `completed` |
| `label` | `person`, `hard_negative`, `ignore` |
| `source` | `candidate_union` 또는 `manual` |
| `candidate_id` | 후보에서 시작한 주석의 원본 ID |
| `rejected_candidate_ids` | 사람이 명시적으로 거부한 후보 |
| `tags` | 프레임 조건 태그 |
| `notes` | 프레임·주석 설명 |

## annotations/ground_truth_counts.csv

프레임별 사람 수, 하드 네거티브 수, ignore 수, 후보 해결상태를 저장합니다.

## annotations/ground_truth_boxes.csv

주석박스 하나당 한 행을 저장합니다. 탐지 Precision·Recall 평가에 사용합니다.

## annotations/ground_truth_coco.json

COCO 유사 구조의 교환용 파일입니다. `person`, `hard_negative`, `ignore`를 서로 다른 category로 저장합니다.

## evaluation_summary.csv

C·D와 confidence 조합별 계수·탐지 종합지표입니다.

## per_frame_metrics.csv

프레임별 실제·예측 인원수, 오차, TP·FP·FN, 하드 네거티브 적중을 저장합니다.

## condition_metrics.csv

`sample_type`과 프레임 태그별 성능을 집계합니다.


---

# V2.2.2 추가 필드

## `evaluation_zone`

| 필드 | 의미 |
|---|---|
| `zone_id` | 데이터셋별 평가구역 식별자 |
| `type` | `anchor_y_min`, `anchor_y_max`, `anchor_in_polygon`, `full_frame` |
| `anchor` | 기본 `bottom_center` |
| `min_y` | Mixkit에서 350픽셀 |
| `scope` | 적용 데이터셋 범위 |
| `outside_policy` | `qualitative_only` |

## 후보

| 필드 | 의미 |
|---|---|
| `matching_algorithm` | `cross_model_greedy_iou_one_to_one_v1` |
| `match_iou` | C·D 공통후보의 모델 간 IoU |
| `source_count` | 1 또는 2 |
| `representative_model_label` | 화면에 사용할 대표 박스 모델 |
| `evaluation_anchor` | 대표 박스의 평가 앵커 좌표 |
| `evaluation_zone_status` | `in_scope`, `boundary`, `out_of_scope` |
| `requires_review` | 수작업 판정 및 완료조건 포함 여부 |
| `source_zone_membership` | 각 원시 모델박스의 구역 포함 여부 |

## 프레임 후보 요약

| 필드 | 의미 |
|---|---|
| `candidate_count` | 전체 후보 수 |
| `review_candidate_count` | 판정해야 하는 후보 수 |
| `out_of_scope_candidate_count` | 정성 전용 후보 수 |
| `boundary_candidate_count` | 모델 박스들이 경계를 사이에 둔 후보 수 |
| `matched_pair_count` | C·D 1대1 공통후보 수 |

## 평가 추가값

| 필드 | 의미 |
|---|---|
| `out_of_scope_prediction_count` | confidence를 통과했지만 정량구역 밖인 예측 수 |
| `out_of_scope_annotation_count` | 정량구역 밖 정답 수; 정상 주석에서는 0이어야 함 |
| `sample_type_metrics.csv` | 정규 20프레임과 이벤트 4프레임 분리 지표 |
