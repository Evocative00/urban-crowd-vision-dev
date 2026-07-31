from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

from core.detector import Detection
from core.roi_manager import ROIConfig, ROIRegion, save_roi_config
from core.video_processor import count_people_in_video


class FakeDetector:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_info(self) -> dict[str, object]:
        return {"backend": "fake", "resolved_device": "cpu"}

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        return [
            Detection(5, 5, 25, 40, 0.9),
            Detection(70, 5, 90, 40, 0.8),
            Detection(45, 60, 55, 95, 0.7),
        ]


class EmptyDetector:
    @property
    def model_info(self) -> dict[str, object]:
        return {"backend": "empty", "resolved_device": "cpu"}

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        return []


def create_video(path: Path, frame_count: int = 10) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (100, 100),
    )
    assert writer.isOpened()
    for index in range(frame_count):
        frame = np.full((100, 100, 3), index * 5, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def create_roi(path: Path) -> None:
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        source_video="input.mp4",
        regions=[
            ROIRegion(
                id="left",
                name="Left",
                points_px=[(0, 0), (40, 0), (40, 60), (0, 60)],
                points_norm=[(0, 0), (40 / 99, 0), (40 / 99, 60 / 99), (0, 60 / 99)],
                color_bgr=(0, 165, 255),
            ),
            ROIRegion(
                id="right",
                name="Right",
                points_px=[(60, 0), (99, 0), (99, 60), (60, 60)],
                points_norm=[
                    (60 / 99, 0),
                    (1, 0),
                    (1, 60 / 99),
                    (60 / 99, 60 / 99),
                ],
                color_bgr=(255, 180, 0),
            ),
        ],
    )
    save_roi_config(config, path)


def test_full_pipeline_with_cached_rows(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "output.mp4"
    frame_csv = tmp_path / "frames.csv"
    detection_csv = tmp_path / "detections.csv"
    metadata_json = tmp_path / "metadata.json"
    summary_json = tmp_path / "summary.json"
    roi_json = tmp_path / "roi.json"
    used_roi_json = tmp_path / "used_roi.json"
    create_video(input_video)
    create_roi(roi_json)
    fake = FakeDetector()

    summary = count_people_in_video(
        input_path=input_video,
        output_path=output_video,
        csv_path=frame_csv,
        model_name="unused.pt",
        process_every=2,
        smoothing_window=3,
        roi_config_path=roi_json,
        detections_csv_path=detection_csv,
        metadata_path=metadata_json,
        summary_path=summary_json,
        used_roi_config_path=used_roi_json,
        detector=fake,
    )

    assert summary["written_frames"] == 10
    assert summary["processed_frames"] == 5
    assert summary["max_raw_count"] == 3
    assert summary["roi"]["count"] == 2
    assert fake.calls == 5
    assert output_video.exists() and output_video.stat().st_size > 0
    assert used_roi_json.exists()

    with frame_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        frame_rows = list(csv.DictReader(handle))
    assert len(frame_rows) == 10
    assert sum(row["is_inference_frame"] == "True" for row in frame_rows) == 5
    assert frame_rows[0]["roi__left__raw_count"] == "1"
    assert frame_rows[0]["roi__right__raw_count"] == "1"
    assert frame_rows[0]["outside_roi_raw_count"] == "1"
    assert frame_rows[1]["count_status"] == "CACHED"
    assert frame_rows[1]["raw_count"] == frame_rows[0]["raw_count"]

    with detection_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        detection_rows = list(csv.DictReader(handle))
    assert len(detection_rows) == 15
    assert {row["assigned_roi_id"] for row in detection_rows} == {"", "left", "right"}
    assert {row["assignment_status"] for row in detection_rows} == {
        "inside_roi",
        "outside_roi",
    }

    metadata = json.loads(metadata_json.read_text(encoding="utf-8"))
    assert metadata["status"] == "success"
    assert metadata["model"]["backend"] == "fake"
    assert metadata["roi"]["enabled"] is True
    written_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert written_summary["processed_frames"] == 5


def test_no_roi_treats_all_detections_as_outside(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "output.mp4"
    frame_csv = tmp_path / "frames.csv"
    create_video(input_video, frame_count=2)
    fake = FakeDetector()

    summary = count_people_in_video(
        input_video,
        output_video,
        frame_csv,
        detector=fake,
        smoothing_window=1,
    )

    assert summary["roi"]["enabled"] is False
    assert summary["outside_roi_counts"]["max_raw_count"] == 3


def test_empty_detections_produce_valid_outputs(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "output.mp4"
    detections_csv = tmp_path / "detections.csv"
    create_video(input_video, frame_count=2)

    summary = count_people_in_video(
        input_video,
        output_video,
        detections_csv_path=detections_csv,
        detector=EmptyDetector(),
        smoothing_window=1,
    )

    assert summary["max_raw_count"] == 0
    with detections_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows == []


class NonAdditiveSequenceDetector:
    """Three constant-total frames whose component medians are non-additive."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def model_info(self) -> dict[str, object]:
        return {"backend": "sequence", "resolved_device": "cpu"}

    def predict(self, _frame: np.ndarray) -> list[Detection]:
        sequence = [
            # Outside ROI: bottom-center y=95.
            [Detection(43, 60, 49, 95, 0.9), Detection(51, 60, 57, 95, 0.9)],
            # Right ROI.
            [Detection(70, 5, 78, 40, 0.9), Detection(82, 5, 90, 40, 0.9)],
            # Left ROI.
            [Detection(5, 5, 13, 40, 0.9), Detection(20, 5, 28, 40, 0.9)],
        ]
        detections = sequence[min(self.calls, len(sequence) - 1)]
        self.calls += 1
        return detections


def test_stable_additivity_diagnostics_are_explicit(tmp_path: Path) -> None:
    input_video = tmp_path / "input.mp4"
    output_video = tmp_path / "output.mp4"
    frame_csv = tmp_path / "frames.csv"
    roi_json = tmp_path / "roi.json"
    create_video(input_video, frame_count=3)
    create_roi(roi_json)

    summary = count_people_in_video(
        input_video,
        output_video,
        frame_csv,
        roi_config_path=roi_json,
        detector=NonAdditiveSequenceDetector(),
        smoothing_window=3,
        warmup_iterations=0,
    )

    diagnostics = summary["stable_additivity_diagnostics"]["inference_frames"]
    assert diagnostics["mismatch_frames"] == 1
    assert diagnostics["max_absolute_error_people"] == 2

    with frame_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[-1]["smoothed_count"] == "2"
    assert rows[-1]["stable_component_sum"] == "0"
    assert rows[-1]["stable_additivity_error"] == "-2"
