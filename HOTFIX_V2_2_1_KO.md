# V2.2.1 Windows 한글 경로 이미지 입출력 핫픽스

## 해결하는 오류

Windows에서 프로젝트 경로에 한글이 포함될 때 OpenCV의 `cv2.imwrite()` 또는
`cv2.imread()`가 이미지 파일을 저장하거나 읽지 못하는 문제를 해결합니다.

대표 오류:

```text
RuntimeError: Could not write sampled frame: ...\랩실\...\frame_0000.jpg
```

이 오류는 CUDA, YOLO 모델, 원본영상 문제가 아닙니다. 첫 표본 프레임을 JPEG로
저장하는 단계에서 Windows용 OpenCV가 한글 경로를 처리하지 못해 발생합니다.

## 변경 내용

- `cv2.imwrite(path, image)` 대신 `cv2.imencode()`와 Python `Path.open()` 사용
- `cv2.imread(path)` 대신 Python `Path.read_bytes()`와 `cv2.imdecode()` 사용
- V2.2 준비, 후보 미리보기, 주석, 실패사례 오버레이, ROI 미리보기,
  A-D 비교 키프레임의 모든 이미지 입출력에 동일한 방식 적용
- 한글 디렉터리 왕복 저장·읽기 자동시험 추가

## 적용 방법

1. 현재 실행 중인 명령창을 닫습니다.
2. 기존 프로젝트 폴더를 백업합니다.
3. 이 ZIP의 내용물 전체를 기존 `people_counter_roi_v2` 최상위 폴더에 복사하고
   같은 이름의 파일은 덮어씁니다.
4. 이전 실패로 생성된 아래 폴더를 삭제합니다.

```text
data\v2_2_eval\crossing_v2_2_24f
```

5. 프로젝트 폴더에서 다시 실행합니다.

```bat
run_v2_2_prepare.bat
```

## 검증 결과

- Python compileall: 통과
- 전체 pytest: 31개 통과
- 실제 `crossing.mp4`에서 0번·46번 프레임 추출: 통과
- 한글 경로 `/tmp/랩실_v22_test/데이터셋/...` JPEG 저장·읽기: 통과
- 한글 경로 Contact Sheet 생성: 통과

## 임시 우회 방법

핫픽스를 적용하지 않을 경우 프로젝트를 아래처럼 영문 경로로 옮겨도 됩니다.

```text
C:\lab\people_counter_roi_v2
```

단, V2.2.1 핫픽스를 적용하면 현재 한글 경로를 그대로 사용할 수 있습니다.
