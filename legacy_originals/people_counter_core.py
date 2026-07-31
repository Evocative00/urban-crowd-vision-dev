"""
Simple video people-counting demo.

Input: short video file
Output: annotated video + CSV with frame-level people counts

This is an MVP/demo script. It uses a general pretrained YOLO detector and counts
COCO class 0 ('person') detections in each frame. For research-grade crowd counting,
replace this with a head/crowd-counting model and custom data.
"""

from __future__ import annotations

import csv
import statistics
from collections import deque
from pathlib import Path
from typing import Optional

import cv2
from ultralytics import YOLO


PERSON_CLASS_ID = 0  # COCO class id for 'person'


def _open_video(input_path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {input_path}")
    return cap


def count_people_in_video(
    input_path: str | Path,
    output_path: str | Path,
    csv_path: Optional[str | Path] = None,
    model_name: str = "yolo11n.pt",
    conf: float = 0.35,
    imgsz: int = 1280,
    device: Optional[str] = None,
    process_every: int = 1,
    smoothing_window: int = 5,
) -> dict:
    """
    Count visible people in a video and save an annotated result video.

    Parameters
    ----------
    input_path:
        Path to input video.
    output_path:
        Path to save annotated video. MP4 is recommended.
    csv_path:
        Optional CSV path for frame-level count results.
    model_name:
        Ultralytics YOLO model name or local .pt path. Examples: yolo11n.pt, yolo11s.pt, yolov8n.pt.
    conf:
        Confidence threshold for detections.
    imgsz:
        Inference image size. Larger values help small people but slow down processing.
    device:
        Optional device argument for Ultralytics, e.g. "cpu", "0", "cuda:0".
    process_every:
        Analyze every Nth frame. 1 = every frame. Larger values are faster but less smooth.
    smoothing_window:
        Median smoothing window over recent processed frames.

    Returns
    -------
    dict with summary statistics.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if csv_path is not None:
        csv_path = Path(csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)

    if process_every < 1:
        raise ValueError("process_every must be >= 1")
    if not (0.0 < conf <= 1.0):
        raise ValueError("conf must be in (0, 1]")

    model = YOLO(model_name)
    cap = _open_video(input_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    recent_counts: deque[int] = deque(maxlen=max(1, smoothing_window))
    last_boxes: list[tuple[int, int, int, int, float]] = []
    last_raw_count = 0
    last_smoothed_count = 0
    rows: list[dict] = []

    frame_index = 0
    max_count = 0
    processed_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        should_process = frame_index % process_every == 0
        if should_process:
            predict_kwargs = {
                "source": frame,
                "imgsz": imgsz,
                "conf": conf,
                "classes": [PERSON_CLASS_ID],
                "verbose": False,
            }
            if device:
                predict_kwargs["device"] = device

            result = model.predict(**predict_kwargs)[0]
            boxes: list[tuple[int, int, int, int, float]] = []

            if result.boxes is not None:
                for b in result.boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    score = float(b.conf[0]) if b.conf is not None else 0.0
                    boxes.append((x1, y1, x2, y2, score))

            last_boxes = boxes
            last_raw_count = len(boxes)
            recent_counts.append(last_raw_count)
            last_smoothed_count = int(round(statistics.median(recent_counts)))
            max_count = max(max_count, last_smoothed_count)
            processed_frames += 1

            rows.append(
                {
                    "frame_index": frame_index,
                    "timestamp_sec": round(frame_index / fps, 3),
                    "raw_count": last_raw_count,
                    "smoothed_count": last_smoothed_count,
                }
            )

        # Draw boxes from the most recent processed frame.
        for x1, y1, x2, y2, score in last_boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"person {score:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        # English overlay is used because basic OpenCV text rendering does not handle Korean reliably.
        cv2.rectangle(frame, (10, 10), (360, 92), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"People: {last_smoothed_count}",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Raw: {last_raw_count} | Frame: {frame_index}",
            (25, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)
        frame_index += 1

    cap.release()
    writer.release()

    if csv_path is not None:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = ["frame_index", "timestamp_sec", "raw_count", "smoothed_count"]
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(rows)

    average_count = round(sum(r["smoothed_count"] for r in rows) / len(rows), 2) if rows else 0
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "csv_path": str(csv_path) if csv_path else None,
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "processed_frames": processed_frames,
        "average_smoothed_count": average_count,
        "max_smoothed_count": max_count,
    }
