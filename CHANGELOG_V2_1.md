# V2.1 변경기록

## 계수 표시

- ROI 오버레이를 `raw/stable` 동시표시에서 **raw-only**로 변경했습니다.
- 전체 Stable Total을 별도 중앙값 표시로 유지했습니다.
- `stable_component_sum`, `stable_additivity_error`를 프레임 CSV에 추가했습니다.
- 불일치 프레임 수·비율·최대오차를 요약 JSON에 추가했습니다.

## 성능 계측

- 모델 객체 구성시간과 체크포인트 로딩시간을 분리했습니다.
- 실제 분석 전 워밍업 추론을 추가했습니다.
- 추론시간 mean/min/P50/P90/P95/max/stddev를 기록합니다.
- 분석 전체 FPS, 영상처리 루프 FPS, H.264 포함 파이프라인 FPS를 분리했습니다.

## GPU 계측

- `nvidia-ml-py` 직접 NVML 호출로 장치 메모리, 프로세스 VRAM, GPU 사용률, 온도, 전력을 저오버헤드로 표본화합니다.
- 지원되는 드라이버에서는 현재 Python PID의 GPU 메모리를 별도로 기록합니다.
- PyTorch allocator 메모리와 NVML 메모리를 다른 지표로 유지합니다.

## 출력 안정화

- 자동 고유 실험 ID와 폴더를 추가했습니다.
- FFmpeg 기반 H.264 `yuv420p + faststart` 발표용 사본 옵션을 추가했습니다.
- FFmpeg가 없거나 변환에 실패해도 분석결과는 보존합니다.

## 비교실험

- A: YOLO11n / 640 / 0.35
- B: YOLO11n / 960 / 0.35
- C: YOLO11n / 1280 / 0.35
- D: YOLO11s / 1280 / 0.35
- 네 실험을 같은 60프레임·ROI·워밍업·GPU 계측조건으로 실행합니다.
- 비교 요약·대표 프레임·업로드 ZIP을 자동 생성합니다.
