from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.experiment_utils import build_experiment_id, create_unique_directory
from core.roi_manager import ROIConfig, ROIManager, ROIRegion
from core.video_export import export_h264_presentation
from core.visualizer import draw_annotations


def _manager() -> ROIManager:
    config = ROIConfig(
        schema_version="1.0",
        source_width=100,
        source_height=100,
        source_video="test.mp4",
        regions=[
            ROIRegion(
                id="left",
                name="Left",
                points_px=[(0, 0), (50, 0), (50, 99), (0, 99)],
                points_norm=[(0, 0), (50 / 99, 0), (50 / 99, 1), (0, 1)],
                color_bgr=(0, 165, 255),
            )
        ],
    )
    return ROIManager(config, frame_width=100, frame_height=100)


def test_visualizer_roi_labels_are_raw_only(monkeypatch) -> None:
    labels: list[str] = []

    def capture_text(image, text, *args, **kwargs):  # noqa: ANN001
        labels.append(str(text))
        return image

    monkeypatch.setattr(cv2, "putText", capture_text)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    draw_annotations(
        frame,
        detections=[],
        assignments=[],
        roi_manager=_manager(),
        raw_count=3,
        smoothed_count=2,
        roi_raw_counts={"left": 3},
        outside_raw_count=0,
        frame_index=1,
        is_inference_frame=True,
    )

    assert "left: 3" in labels
    assert not any(label.startswith("left:") and "/" in label for label in labels)
    assert "Stable Total (median): 2" in labels
    assert "ROI labels = instant counts" in labels


def test_unique_experiment_directory_never_overwrites(tmp_path: Path) -> None:
    experiment_id = build_experiment_id(
        model_name="models/yolo11n.pt",
        imgsz=640,
        confidence=0.35,
        max_frames=60,
        label="A",
        timestamp="20260723T000000Z",
    )
    first = create_unique_directory(tmp_path, experiment_id)
    second = create_unique_directory(tmp_path, experiment_id)
    assert first.name == experiment_id
    assert second.name == f"{experiment_id}_02"


def test_h264_export_reports_missing_ffmpeg(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    source.write_bytes(b"not a real video, but FFmpeg should not be reached")
    result = export_h264_presentation(
        source,
        tmp_path / "out.mp4",
        ffmpeg_path=tmp_path / "definitely_missing_ffmpeg.exe",
    )
    assert result["status"] == "skipped_ffmpeg_not_found"
    assert not (tmp_path / "out.mp4").exists()


def test_ffmpeg_auto_resolution_finds_bundled_binary() -> None:
    from core.video_export import resolve_ffmpeg

    resolved = resolve_ffmpeg()
    assert resolved is not None
    assert Path(resolved).is_file()


def test_nvml_monitor_is_best_effort_without_driver_or_package() -> None:
    from core.gpu_monitor import NvmlGpuMonitor

    summary = NvmlGpuMonitor(0, interval_seconds=0.05).start().stop()
    assert summary["backend"].startswith("pynvml")
    assert "available" in summary
    assert "process_memory_used_mb" in summary
