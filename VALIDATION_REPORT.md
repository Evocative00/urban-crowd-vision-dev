# V2.1 구현·검증 보고서

## 검증 범위

V2.1의 자동·통합시험은 결정적 가짜 탐지기와 합성영상을 사용해 다음을 검증했습니다.

- 기존 `count_people_in_video()` 주요 위치 인자 호환
- 복수 다각형 ROI 배정과 outside 분리
- 바운딩박스 하단 중앙점 산출
- 원시 계수 불변식
- 추론·캐시 프레임 구분과 캐시 원본 프레임 기록
- 프레임별·객체별 CSV
- 실행 메타데이터·요약 JSON
- Stable Count 비가산성 진단
- ROI 화면의 raw-only 표시
- 고유 실험폴더 생성과 덮어쓰기 방지
- 직접 NVML 모니터가 unavailable 환경에서도 분석을 중단하지 않는 동작
- 시스템 FFmpeg 또는 `imageio-ffmpeg` 자동 탐색
- H.264/yuv420p/faststart 출력 및 디코딩

## 자동시험 결과

```text
python -m compileall .
python -m pytest -q
.................
17 passed
```

## 합성 통합시험

- 입력: 320×180, 10 FPS, 12프레임 합성영상
- 처리간격: 2
- 실제 추론행: 6
- ROI: 좌·우 2개와 ROI 사이 outside 간격
- 출력: mp4v 분석영상, H.264 발표영상, CSV 2종, JSON 2종, 사용 ROI 복사본
- H.264 확인: `codec_name=h264`, `pix_fmt=yuv420p`, `nb_frames=12`
- 가짜 탐지기는 warmup 메서드를 제공하지 않아 비집계 워밍업을 안전하게 건너뜀
- 분석·발표 영상 모두 OpenCV/FFprobe 디코딩 통과

검증 산출물은 `validation/`에 포함됩니다.

```text
synthetic_analysis_v2_1.mp4
synthetic_presentation_h264_v2_1.mp4
synthetic_frame_counts_v2_1.csv
synthetic_detections_v2_1.csv
synthetic_run_metadata_v2_1.json
synthetic_run_summary_v2_1.json
synthetic_roi_v2_1.json
synthetic_used_roi_v2_1.json
synthetic_frame_0006_v2_1.jpg
```

## 체크포인트 무결성

배포본 생성 시 `models/CHECKSUMS_SHA256.txt`와 루트 `MANIFEST_SHA256.txt`를 다시 산출합니다. 모델 파일은 제공받은 `yolo11n.pt`, `yolo11s.pt`의 로컬 사본이며, ZIP 생성 전 PyTorch 체크포인트 컨테이너 CRC를 검사합니다.

## 사용자 RTX 3070 환경에서 남은 검증

현재 패키지 제작 환경에는 CUDA GPU와 Ultralytics 실행환경이 없으므로 다음은 사용자 데스크톱에서 확인해야 합니다.

- YOLO11n/YOLO11s 실제 체크포인트 로딩과 워밍업
- 640/960/1280 실제 추론시간 P50·P95
- 직접 NVML 프로세스 VRAM 지원 여부
- GPU 사용률·온도·전력 표본
- A–D 비교실험의 실제 탐지결과와 원거리 사람 검출 증가

이 검증은 `run_comparison.py`가 생성하는 `comparison_bundle.zip`으로 수행합니다. 전체 594프레임 실행은 비교 결과 판정 전까지 보류합니다.
