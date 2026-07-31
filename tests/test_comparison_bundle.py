from __future__ import annotations

import zipfile
from pathlib import Path

import cv2
import numpy as np

from run_comparison import _build_upload_bundle, _extract_keyframes


def _create_video(path: Path, frames: int = 3) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), 20 + index * 20, dtype=np.uint8))
    writer.release()


def test_keyframe_extraction_uses_requested_indices(tmp_path: Path) -> None:
    video = tmp_path / "analysis_result.mp4"
    _create_video(video, frames=3)
    saved = _extract_keyframes(video, tmp_path / "keyframes", [0, 1, 2])
    assert [path.name for path in saved] == [
        "frame_0000.jpg",
        "frame_0001.jpg",
        "frame_0002.jpg",
    ]
    assert all(path.stat().st_size > 0 for path in saved)


def test_upload_bundle_excludes_large_analysis_video_by_default(tmp_path: Path) -> None:
    for filename in (
        "comparison_plan.json",
        "comparison_summary.json",
        "comparison_summary.csv",
        "comparison_report.md",
        "UPLOAD_README.txt",
    ):
        (tmp_path / filename).write_text("test", encoding="utf-8")

    run_dir = tmp_path / "A_yolo11n_i640_c35"
    (run_dir / "keyframes").mkdir(parents=True)
    for filename in (
        "run_metadata.json",
        "run_summary.json",
        "frame_counts.csv",
        "detections.csv",
        "used_roi_config.json",
        "presentation_h264.mp4",
        "analysis_result.mp4",
    ):
        (run_dir / filename).write_bytes(b"artifact")
    (run_dir / "keyframes" / "frame_0000.jpg").write_bytes(b"jpg")

    bundle = _build_upload_bundle(tmp_path, include_analysis_videos=False)
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())

    assert "A_yolo11n_i640_c35/presentation_h264.mp4" in names
    assert "A_yolo11n_i640_c35/keyframes/frame_0000.jpg" in names
    assert "A_yolo11n_i640_c35/analysis_result.mp4" not in names


def test_frame_count_comparison_merges_runs_and_calculates_a_delta(tmp_path: Path) -> None:
    from run_comparison import _write_frame_count_comparison

    rows = []
    for label, values in (("A", [2, 3]), ("B", [4, 3])):
        run_dir = tmp_path / label
        run_dir.mkdir()
        (run_dir / "frame_counts.csv").write_text(
            "frame_index,timestamp_sec,raw_count,smoothed_count\n"
            f"0,0.0,{values[0]},{values[0]}\n"
            f"1,0.1,{values[1]},{values[1]}\n",
            encoding="utf-8-sig",
        )
        rows.append({"status": "success", "label": label, "run_directory": str(run_dir)})

    output = _write_frame_count_comparison(tmp_path, rows)
    with output.open("r", encoding="utf-8-sig", newline="") as handle:
        result = list(__import__("csv").DictReader(handle))

    assert result[0]["A_raw_count"] == "2"
    assert result[0]["B_raw_count"] == "4"
    assert result[0]["B_minus_A_raw_count"] == "2"
    assert result[1]["B_minus_A_raw_count"] == "0"
