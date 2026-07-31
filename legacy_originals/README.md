# 영상 기반 사람 수 인식 간단 데모

이 폴더는 교수님께 보여드릴 수 있는 아주 간단한 MVP입니다.
짧은 영상 파일을 입력하면 YOLO 사전학습 모델로 `person` 객체를 탐지하고, 프레임별 사람 수를 영상 위에 표시합니다.

## 1. 설치

Python 3.10 이상 권장.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

처음 실행할 때 `yolo11n.pt` 모델 파일이 자동 다운로드될 수 있으므로 인터넷 연결이 필요할 수 있습니다.

## 2. 명령행 실행

같은 폴더에 `sample.mp4`를 넣고 실행합니다.

```bash
python run_demo.py --input sample.mp4 --output result_people_count.mp4 --csv people_counts.csv
```

좀 더 정확하게 보고 싶으면 다음처럼 `yolo11s.pt`와 큰 이미지 크기를 사용합니다. 대신 느려질 수 있습니다.

```bash
python run_demo.py --input sample.mp4 --model yolo11s.pt --imgsz 1280 --conf 0.30
```

CPU만 있다면 느릴 수 있으므로 아주 짧은 영상, 720p~1080p, 10~30초 정도를 권장합니다.

## 3. 웹 데모 실행

```bash
streamlit run app_streamlit.py
```

브라우저가 열리면 짧은 영상 파일을 업로드하고 `분석 시작`을 누르면 됩니다.

## 4. 결과물

- `result_people_count.mp4`: 사람 박스와 현재 인원수가 표시된 결과 영상
- `people_counts.csv`: 프레임별 raw count와 smoothing count

## 5. 중요한 한계

이 코드는 연구용 최종 시스템이 아니라 시연용입니다.

- COCO 사전학습 모델의 `person` 클래스만 세므로, 상부 CCTV/고밀도 군중에서는 정확도가 떨어질 수 있습니다.
- 사진, 광고판, 반사상, 마네킹 등을 완벽히 제외하지 못합니다.
- 완전히 가려진 사람은 셀 수 없습니다.
- 최종 연구 시스템에서는 머리 탐지 모델, 자체 데이터 학습, ROI 보정, 혼잡도 산정이 별도로 필요합니다.

그래도 교수님께 “영상에서 사람을 탐지하고 현재 프레임의 사람 수를 산출하는 최소 기능”을 보여주기에는 충분합니다.
