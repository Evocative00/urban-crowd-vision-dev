# V2.3 현장 시험촬영·장소별 프로파일 사용안내

## 1. V2.3의 목적

V2.3은 Mixkit에 맞춘 설정을 실제 현장에 그대로 강제하지 않는다. 장소마다 별도의 프로파일을 만들고 아래 항목을 독립적으로 기록한다.

- 시험영상 규격과 무결성
- 카메라 고정 여부와 화질
- 가장 먼 사람의 영상상 크기
- 장소별 다각형 ROI
- 영상과 지도에서 공통으로 보이는 지면 기준점
- 지도 축척 또는 실측 축척
- 현재 허용 가능한 공간분석 등급

Mixkit 기준선 `YOLO11s / imgsz 1280 / confidence 0.15`는 **현장 사전진단의 시작점**일 뿐이다. 실제 성수 골목과 교내 검증장소는 별도 정답으로 다시 검증한다.

---

## 2. 배포본 적용 후 검사

가상환경을 활성화한다.

```bat
.venv\Scripts\activate.bat
```

버전을 확인한다.

```bat
type VERSION
```

정상 결과:

```text
2.3.0
```

V2.3 전용 시험만 실행한다.

```bat
python -m pytest -q ^
  tests\test_v2_3_site_profile.py ^
  tests\test_v2_3_calibration.py ^
  tests\test_v2_3_person_scale.py ^
  tests\test_v2_3_video_qc.py ^
  tests\test_v2_3_mixkit_baseline.py
```

정상 결과:

```text
14 passed
```

기존 프로젝트가 어떤 패치 계보로 구성됐는지에 따라 전체 `pytest` 개수는 달라질 수 있다. V2.3에서는 전체 개수를 고정 게이트로 사용하지 않는다.

---

## 3. Mixkit 전체 594프레임 스트레스·데모 1회 실행

원본 영상이 아래 위치에 있어야 한다.

```text
data\raw_videos\crossing.mp4
```

실행:

```bat
run_v2_3_mixkit_stress.bat
```

고정 조건:

```text
YOLO11s
imgsz 1280
confidence 0.15
모든 594프레임 처리
Mixkit 전용 y>=350 ROI 병행 표시
H.264 발표용 영상 생성
```

결과:

```text
outputs\v2_3_mixkit_stress\<실험 ID>\
├─ analysis_result.mp4
├─ presentation_h264.mp4
├─ frame_counts.csv
├─ detections.csv
├─ run_metadata.json
├─ run_summary.json
├─ used_roi_config.json
├─ frozen_baseline_used.json
├─ stress_test_report.md
├─ mixkit_stress_metrics_bundle.zip
└─ mixkit_stress_demo_bundle.zip
```

채팅 검토에는 용량이 작은 `mixkit_stress_metrics_bundle.zip`을 우선 사용한다. 발표용 영상까지 함께 전달할 때만 `mixkit_stress_demo_bundle.zip`을 사용한다.

이 실행은 새 정확도 평가가 아니다. 고밀도 과소계수와 광고 인물 오탐을 포함한 스트레스 테스트·데모다.

---

## 4. iPhone 14 Pro Max 시험촬영 표준

```text
일반 비디오 모드
4K / 30fps
후면 메인카메라 1×
높은 호환성(H.264)
HDR 비활성화
디지털 줌 금지
촬영 중 화각 변경 금지
삼각대 또는 단단한 고정 거치
권장 시험길이 30~60초
```

카메라는 가능한 한 상부에서 아래쪽을 보는 CCTV형 사선 시점으로 고정한다. 사람의 발 위치, 골목 경계, 지도와 공통으로 찾을 수 있는 고정 지면점이 보여야 한다.

---

## 5. 장소 프로파일 생성

배치파일 실행:

```bat
run_v2_3_init_site.bat
```

예시 입력:

```text
Site ID: seongsu_alley_01
Site name: 성수 골목 후보 1
Role: seongsu_alley
Trial video: C:\촬영영상\seongsu_trial_01.mov
AOI: Seongsu
Target grade: B
```

생성 구조:

```text
data\sites\seongsu_alley_01\
├─ site_profile.json
├─ videos\
├─ qc\
├─ roi\
├─ calibration\
├─ person_scale\
└─ analysis\
```

대용량 4K 원본은 기본적으로 복사하지 않고 경로와 SHA-256을 기록한다.

---

## 6. 시험영상 자동 품질검사

실행:

```bat
run_v2_3_video_qc.bat
```

`site_profile.json` 경로를 입력한다.

자동 확인 항목:

- 해상도와 화면방향
- FPS
- H.264/HEVC 여부
- HDR 관련 메타데이터
- 영상 길이
- 표본 프레임 선명도와 노출
- 특징점 기반 카메라 움직임 추정
- 12개 분산 표본 Contact Sheet
- YOLO11s/1280/0.15 기준 사람박스 크기 사전진단

결과 폴더에는 `video_qc_bundle.zip`이 생성된다.

자동 흔들림 검사는 움직이는 군중의 영향을 받을 수 있다. `contact_sheet.jpg`를 직접 열어 카메라 화각이 변하지 않았는지 확인해야 한다.

---

## 7. 수동 촬영검토 기록

Contact Sheet를 확인한 뒤 실행한다.

```bat
run_v2_3_confirm_manual_review.bat
```

모두 `yes`여야 통과한다.

```text
카메라가 고정됐는가?
지면 경계와 고정 특징점이 보이는가?
분석 ROI 전체가 한 화면에 포함되는가?
외부 공유영상 얼굴 블러 계획을 확인했는가?
```

---

## 8. 가장 먼 사람 크기 확인

실행:

```bat
run_v2_3_person_scale.bat
```

대표 프레임에서 **가장 멀리 있으면서 개별 구분이 가능한 사람 3~5명**을 드래그해 박스로 표시한다.

판정은 원본 4K 픽셀 수를 그대로 보지 않고 `imgsz=1280`으로 축소됐을 때의 유효 사람박스 높이를 사용한다.

```text
favorable: 최소 유효 높이 67px 이상
caution: 40~66.999px
poor: 40px 미만
```

이 값은 촬영구도 진단이며 정확도 보증값은 아니다.

---

## 9. 장소별 ROI 생성

실행:

```bat
run_v2_3_site_roi.bat
```

ROI는 사람의 몸체가 아니라 바운딩박스 하단 중앙점, 즉 지면 접점이 놓이는 실제 골목 경계를 따라 그린다.

권장 ROI 예시:

```text
골목 진입구
중앙 병목구간
체류·대기구간
골목 출구
분석 제외구역
```

ROI끼리는 겹치지 않게 만든다.

---

## 10. 영상–지도 공통 기준점 등록

지도 또는 항공사진 캡처를 준비한 뒤 실행한다.

```bat
run_v2_3_control_points.bat
```

왼쪽 영상에서 지면점을 클릭한 뒤 오른쪽 지도에서 동일한 점을 클릭한다. 최소 4쌍이 필요하다.

사용 가능한 점:

- 건물 모서리의 지면 접점
- 골목 경계 꺾임점
- 맨홀 중심
- 노면표시 교차점
- 고정 배수구 또는 시설물

사용하면 안 되는 점:

- 사람
- 차량
- 이동식 간판
- 나뭇가지처럼 위치가 불안정한 물체

이 단계만 완료하면 지도 픽셀로 투영할 수 있지만 아직 사람/㎡를 계산할 수 없다.

---

## 11. 지도 축척 등록

지도 서비스의 거리측정 기능 등으로 두 점 사이 거리를 확인한 뒤 실행한다.

```bat
run_v2_3_map_scale.bat
```

지도 이미지에서 같은 두 점을 클릭하고 알려진 거리(m)를 입력한다.

```text
지도 기반 거리 + 영상–지도 대응점 → 잠정 B등급
현장 실측 거리 + 대응점 → 잠정 A등급
대응점만 있고 축척 없음 → C등급
영상 ROI만 있음 → C등급
공간정보 없음 → D등급
```

B등급 결과는 반드시 `지도 기반 추정밀도` 또는 `추정 사람/㎡`라고 표현한다.

---

## 12. 장소 상태 확인

실행:

```bat
run_v2_3_site_status.bat
```

주요 판정:

```text
ready_for_detection_poc
ready_for_map_projection
ready_for_density_estimate
ready_for_basic_tracking
```

V2.3에서는 탐지·촬영·공간보정 준비까지 확인한다. ByteTrack, 실제 혼잡단계, 사람/㎡ 최종 산출은 현장별 탐지 정답 평가가 끝난 뒤 다음 게이트에서 구현한다.

---

## 13. 현재 단계에서 금지되는 해석

- Mixkit confidence 0.15를 성수 골목의 최종값으로 고정하지 않는다.
- 지도 축척이 없는데 사람/㎡를 만들지 않는다.
- 자동 흔들림 수치만으로 카메라 고정을 확정하지 않는다.
- YOLO가 탐지한 작은 박스 분포만으로 미탐이 없다고 판단하지 않는다.
- 한 장소 결과를 모든 도시 골목에 일반화하지 않는다.
- 혼잡단계를 군중사고 발생확률로 표현하지 않는다.
