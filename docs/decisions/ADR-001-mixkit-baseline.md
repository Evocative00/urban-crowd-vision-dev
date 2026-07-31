# ADR-001: Mixkit 스트레스 기준선 동결

## 상태
Accepted

## 결정
Mixkit 전체 594프레임 스트레스 데모에는 YOLO11s, imgsz 1280, confidence 0.15를 사용한다.

## 근거
Precision 0.90 이상 조건을 만족하면서 MAE·WAPE가 가장 낮고 Recall·F1이 우수했다.

## 제한
이 설정은 공개 교차로 영상에 대한 기준선이다. 교내 검증장소와 성수 골목에서는 새 ROI·새 정답으로 재검증한다.
