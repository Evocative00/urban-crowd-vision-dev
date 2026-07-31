# V2.0 → V2.1 업그레이드 절차

## 권장: 기존 폴더에 패치 적용

1. 실행 중인 Streamlit과 명령 프롬프트 작업을 종료합니다.
2. 기존 프로젝트 폴더를 복사하거나 코드 파일만 `backup_v2_0`에 백업합니다.
3. V2.1 patch ZIP의 **내용물**을 기존 `people_counter_roi_v2` 폴더에 덮어씁니다.
4. 기존 `.venv`와 `data/raw_videos/crossing.mp4`는 삭제하지 않습니다.
5. 프로젝트 폴더에서 다음을 실행합니다.

```bat
.venv\Scripts\activate.bat
python -m pip install -r requirements-dev.txt
python -m pip check
python -m compileall .
python -m pytest -q
```

6. `17 passed`가 나오면 비교실험을 실행합니다.

```bat
python run_comparison.py --input data\raw_videos\crossing.mp4 --roi-config config\roi_crossing_example.json --device 0 --frames 60
```

## 새 독립 폴더로 설치

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
```

CUDA 지원 PyTorch를 설치한 뒤:

```bat
python -m pip install -r requirements.txt
```

기존 프로젝트에서 다음을 새 폴더로 복사합니다.

```text
data/raw_videos/crossing.mp4
```

모델은 full ZIP에 포함되어 있습니다.

## 이전 결과 보존

V2.1은 기본적으로 `outputs/runs/<고유 ID>`와 `outputs/comparisons/<고유 ID>`를 사용하므로 이전 출력파일을 덮어쓰지 않습니다. 명시적인 `--output`, `--csv`, `--metadata` 경로를 직접 지정할 때는 경로 중복을 사용자가 관리해야 합니다.

## V2.1 추가 의존성

`requirements.txt`는 성공한 RTX 3070 스모크 테스트의 상위 런타임 패키지 버전을 고정하며, GPU 계측용 `nvidia-ml-py`와 H.264 변환용 `imageio-ffmpeg`를 추가합니다. `requirements-dev.txt`는 여기에 자동시험용 `pytest`를 추가합니다. CUDA 지원 PyTorch `2.12.1+cu126`은 기존 설치를 유지합니다.
