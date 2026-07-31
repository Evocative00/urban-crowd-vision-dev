from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from people_counter_core import count_people_in_video


st.set_page_config(page_title="Simple People Counting Demo", layout="centered")
st.title("영상 기반 사람 수 인식 데모")
st.write("짧은 영상을 업로드하면 YOLO 사전학습 모델로 사람을 탐지하고 프레임별 인원수를 표시합니다.")

uploaded = st.file_uploader("짧은 영상 파일 업로드", type=["mp4", "mov", "avi", "mkv"])

col1, col2 = st.columns(2)
with col1:
    model_name = st.selectbox("모델", ["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"], index=0)
    conf = st.slider("신뢰도 임계값", min_value=0.10, max_value=0.90, value=0.35, step=0.05)
with col2:
    imgsz = st.selectbox("추론 이미지 크기", [640, 960, 1280, 1536], index=2)
    process_every = st.selectbox("처리 프레임 간격", [1, 2, 3, 5], index=0)

run = st.button("분석 시작", type="primary", disabled=uploaded is None)

if run and uploaded is not None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        input_path = tmpdir_path / uploaded.name
        output_path = tmpdir_path / "result_people_count.mp4"
        csv_path = tmpdir_path / "people_counts.csv"
        input_path.write_bytes(uploaded.read())

        with st.spinner("영상 분석 중입니다..."):
            summary = count_people_in_video(
                input_path=input_path,
                output_path=output_path,
                csv_path=csv_path,
                model_name=model_name,
                conf=conf,
                imgsz=imgsz,
                process_every=process_every,
            )

        st.success("분석 완료")
        st.json(summary)

        output_bytes = output_path.read_bytes()
        csv_bytes = csv_path.read_bytes()
        counts_df = pd.read_csv(csv_path)

        st.subheader("결과 영상")
        st.video(output_bytes)

        st.subheader("프레임별 인원수")
        st.dataframe(counts_df, use_container_width=True)

        st.download_button("결과 영상 다운로드", output_bytes, file_name="result_people_count.mp4", mime="video/mp4")
        st.download_button("CSV 다운로드", csv_bytes, file_name="people_counts.csv", mime="text/csv")
