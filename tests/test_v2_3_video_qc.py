from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.detector import Detection
from core.v2_3_video_qc import (
    VideoProbe,
    create_contact_sheet,
    evaluate_recording_standard,
    extract_sample_frames,
    probe_video_opencv,
    run_video_qc,
    uniform_frame_indices,
)


class FakeDetector:
    @property
    def model_info(self) -> dict[str, object]:
        return {"backend": "fake", "confidence_threshold": 0.15}

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        return [Detection(20, 20, 80, 150, 0.9), Detection(120, 30, 160, 90, 0.8)]


def create_textured_video(path: Path, *, width: int = 320, height: int = 180, frames: int = 20, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    assert writer.isOpened()
    rng = np.random.default_rng(42)
    base = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    for index in range(frames):
        frame = base.copy()
        cv2.rectangle(frame, (10 + index, 50), (40 + index, 100), (0, 0, 255), -1)
        writer.write(frame)
    writer.release()


def test_uniform_indices() -> None:
    assert uniform_frame_indices(10, 4) == [0, 3, 6, 9]


def test_probe_extract_and_contact_sheet(tmp_path: Path) -> None:
    video = tmp_path / "한글영상.mp4"
    create_textured_video(video)
    probe = probe_video_opencv(video)
    assert probe.width == 320
    assert probe.height == 180
    records = extract_sample_frames(video, output_dir=tmp_path / "샘플", frame_indices=[0, 10, 19])
    assert len(records) == 3
    sheet = create_contact_sheet([row["path"] for row in records], output_path=tmp_path / "시트.jpg")
    assert sheet.is_file() and sheet.stat().st_size > 0


def test_recording_standard_rules() -> None:
    probe = VideoProbe(3840, 2160, 30.0, 1200, 40.0, "avc1")
    report = evaluate_recording_standard(
        probe=probe,
        ffmpeg_info={"codec": "h264", "hdr_detected": False},
        image_quality={
            "sharpness_laplacian_variance": {"median": 100.0},
            "dark_fraction_lt16": {"median": 0.01},
            "bright_fraction_gt239": {"median": 0.01},
        },
        motion={
            "status": "measured",
            "translation_ratio": {"p95": 0.0005},
            "absolute_rotation_deg": {"p95": 0.05},
        },
    )
    assert report["overall_status"] == "pass"


def test_run_video_qc_with_fake_detector(tmp_path: Path) -> None:
    video = tmp_path / "trial.mp4"
    create_textured_video(video)
    output = tmp_path / "qc"
    report = run_video_qc(
        video_path=video,
        output_dir=output,
        sample_count=4,
        detector=FakeDetector(),
    )
    assert report["status"] == "success"
    assert report["detection_diagnostics"]["total_detections"] == 8
    assert (output / "video_qc.json").is_file()
    assert (output / "video_qc_report.md").is_file()
    assert (output / "contact_sheet.jpg").is_file()
