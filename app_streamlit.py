from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

from people_counter_core import count_people_in_video


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_OPTIONS = sorted((PROJECT_ROOT / "models").glob("*.pt"))


st.set_page_config(page_title="ROI People Counting v2.1", layout="wide")
st.title("ROI 기반 사람 탐지·인원계수 v2.1")
st.caption(
    "사람을 비식별 객체로 탐지하고 바운딩박스 하단 중앙점을 기준으로 복수 다각형 ROI에 배정합니다."
)
st.info(
    "ROI 라벨은 순간 탐지 수만 표시합니다. Stable Total은 최근 처리 프레임의 중앙값으로, "
    "화면 표시 안정화를 위한 보조값이며 ROI별 값의 합과 항상 일치하지는 않습니다."
)

with st.expander("ROI JSON 만드는 방법", expanded=False):
    st.code(
        "python create_roi.py --input data/raw_videos/sample.mp4 "
        "--output config/roi_config.json --preview config/roi_preview.jpg "
        "--names \"ROI A,ROI B\"",
        language="bash",
    )
    st.write("브라우저 내부 그리기 대신 OpenCV 편집기에서 만든 JSON을 업로드합니다.")

uploaded_video = st.file_uploader(
    "분석할 원본 영상",
    type=["mp4", "mov", "avi", "mkv"],
)
uploaded_roi = st.file_uploader("ROI 설정 JSON (선택)", type=["json"])
if uploaded_roi is None:
    st.info("ROI JSON이 없으면 전체 탐지 수만 계산하고 모든 탐지는 outside ROI로 기록됩니다.")

left, middle, right = st.columns(3)
with left:
    if MODEL_OPTIONS:
        model_path = st.selectbox(
            "모델",
            MODEL_OPTIONS,
            format_func=lambda path: path.name,
        )
    else:
        model_path = st.text_input("모델 경로", value="models/yolo11n.pt")
    conf = st.slider("신뢰도 임계값", 0.10, 0.90, 0.35, 0.05)
with middle:
    imgsz = st.selectbox("추론 이미지 크기", [640, 960, 1280, 1536], index=0)
    process_every = st.selectbox("처리 프레임 간격", [1, 2, 3, 5], index=0)
with right:
    smoothing_window = st.slider("중앙값 창(처리 프레임 수)", 1, 31, 5, 2)
    device = st.selectbox("장치", ["auto", "cpu", "0"], index=0)

advanced = st.expander("고급 출력·성능 설정", expanded=False)
with advanced:
    warmup_iterations = st.number_input(
        "워밍업 반복", min_value=0, max_value=20, value=3, step=1
    )
    make_h264 = st.checkbox("브라우저용 H.264 영상 생성", value=True)
    h264_crf = st.slider("H.264 CRF (낮을수록 고화질·대용량)", 18, 32, 23, 1)
    gpu_monitor = st.checkbox("NVML 기반 GPU 모니터링", value=True)

run = st.button("분석 시작", type="primary", disabled=uploaded_video is None)

if run and uploaded_video is not None:
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir)
        input_path = temp_path / Path(uploaded_video.name).name
        output_path = temp_path / "analysis_result.mp4"
        presentation_path = temp_path / "presentation_h264.mp4"
        frame_csv = temp_path / "frame_counts.csv"
        detections_csv = temp_path / "detections.csv"
        metadata_json = temp_path / "run_metadata.json"
        summary_json = temp_path / "run_summary.json"
        roi_path = None
        used_roi_path = None

        input_path.write_bytes(uploaded_video.getvalue())
        if uploaded_roi is not None:
            roi_path = temp_path / "roi_config.json"
            used_roi_path = temp_path / "used_roi_config.json"
            roi_path.write_bytes(uploaded_roi.getvalue())

        with st.spinner("영상 분석 중입니다..."):
            try:
                summary = count_people_in_video(
                    input_path=input_path,
                    output_path=output_path,
                    csv_path=frame_csv,
                    model_name=str(model_path),
                    conf=conf,
                    imgsz=imgsz,
                    device=device,
                    process_every=process_every,
                    smoothing_window=smoothing_window,
                    roi_config_path=roi_path,
                    detections_csv_path=detections_csv,
                    metadata_path=metadata_json,
                    summary_path=summary_json,
                    used_roi_config_path=used_roi_path,
                    presentation_video_path=(presentation_path if make_h264 else None),
                    h264_crf=h264_crf,
                    warmup_iterations=int(warmup_iterations),
                    enable_gpu_monitor=gpu_monitor,
                    experiment_id="streamlit_session",
                    run_label="Streamlit analysis",
                )
            except Exception as exc:
                st.error(f"분석 실패: {type(exc).__name__}: {exc}")
                st.stop()

        artifact_paths = [
            output_path,
            frame_csv,
            detections_csv,
            metadata_json,
            summary_json,
        ]
        if used_roi_path is not None and used_roi_path.exists():
            artifact_paths.append(used_roi_path)
        if presentation_path.exists():
            artifact_paths.append(presentation_path)
        artifacts = {path.name: path.read_bytes() for path in artifact_paths}

        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename, content in artifacts.items():
                archive.writestr(filename, content)

        preview_name = (
            presentation_path.name if presentation_path.name in artifacts else output_path.name
        )
        st.session_state["analysis_result"] = {
            "summary": summary,
            "video": artifacts[preview_name],
            "video_name": preview_name,
            "frames_df": pd.read_csv(io.BytesIO(artifacts[frame_csv.name])),
            "detections_df": pd.read_csv(io.BytesIO(artifacts[detections_csv.name])),
            "zip": zip_buffer.getvalue(),
        }

if "analysis_result" in st.session_state:
    result = st.session_state["analysis_result"]
    st.success("분석 완료")
    st.subheader("실행 요약")
    st.json(result["summary"], expanded=False)

    st.subheader("결과 영상")
    st.video(result["video"])
    st.caption(f"미리보기 파일: {result['video_name']}")

    counts_tab, detections_tab = st.tabs(["프레임별 계수", "객체별 탐지 로그"])
    with counts_tab:
        st.dataframe(result["frames_df"], use_container_width=True, height=420)
    with detections_tab:
        st.dataframe(result["detections_df"], use_container_width=True, height=420)

    st.download_button(
        "전체 결과 ZIP 다운로드",
        result["zip"],
        file_name="people_counter_roi_v2_1_outputs.zip",
        mime="application/zip",
        type="primary",
    )
