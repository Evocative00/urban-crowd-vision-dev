# 60프레임 모델·입력크기 비교 프로토콜

## 고정조건

- 입력: `data/raw_videos/crossing.mp4`
- 구간: 첫 60프레임
- FPS: 원본 30 FPS
- 처리간격: 1
- confidence: 0.35
- 중앙값 창: 5 처리 프레임
- ROI: `config/roi_crossing_example.json`
- GPU: RTX 3070, device 0
- 워밍업: 3회

## 변경조건

| Label | Model | imgsz |
|---|---|---:|
| A | YOLO11n | 640 |
| B | YOLO11n | 960 |
| C | YOLO11n | 1280 |
| D | YOLO11s | 1280 |

## 1차 판독항목

- 전체·ROI별 평균 및 최대 탐지 수
- 상단 원거리 군중의 탐지 증가 여부
- 명백한 비사람 오탐 증가 여부
- box height 분포
- 추론 P50·P95
- 분석 FPS
- 프로세스 및 장치 GPU 메모리
- GPU 사용률과 온도

## 해석 제한

이 비교는 정확도 평가가 아닙니다. 탐지 수 증가는 미탐 감소 또는 오탐 증가일 수 있습니다. 대표 프레임의 수작업 정답을 작성한 뒤에만 최종 모델·입력크기·confidence를 선정합니다.

## 자동 비교 산출물

`frame_count_comparison.csv`에는 A–D의 프레임별 raw/stable 계수와 B·C·D의 A 대비 raw 계수 차이가 병합됩니다.
