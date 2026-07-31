"""Video processing pipeline for person detection and polygonal ROI counting."""

from __future__ import annotations

import csv
import statistics
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from .detector import PersonDetector, UltralyticsPersonDetector
from .gpu_monitor import NvmlGpuMonitor, resolve_cuda_device_index
from .performance import summarize_durations_ms
from .roi_manager import ROIConfig, ROIManager, ROIRegion, load_roi_config, save_roi_config
from .runtime_info import collect_runtime_info, sha256_file, utc_now_iso, write_json
from .video_export import export_h264_presentation
from .visualizer import draw_annotations


@dataclass(slots=True)
class RunningCountStats:
    samples: int = 0
    sum_raw: int = 0
    sum_smoothed: int = 0
    min_raw: int | None = None
    max_raw: int = 0
    min_smoothed: int | None = None
    max_smoothed: int = 0

    def add(self, raw: int, smoothed: int) -> None:
        self.samples += 1
        self.sum_raw += int(raw)
        self.sum_smoothed += int(smoothed)
        self.min_raw = raw if self.min_raw is None else min(self.min_raw, raw)
        self.max_raw = max(self.max_raw, raw)
        self.min_smoothed = (
            smoothed if self.min_smoothed is None else min(self.min_smoothed, smoothed)
        )
        self.max_smoothed = max(self.max_smoothed, smoothed)

    def as_dict(self) -> dict[str, Any]:
        divisor = self.samples or 1
        return {
            "samples": self.samples,
            "average_raw_count": round(self.sum_raw / divisor, 3) if self.samples else 0.0,
            "average_smoothed_count": (
                round(self.sum_smoothed / divisor, 3) if self.samples else 0.0
            ),
            "min_raw_count": self.min_raw if self.min_raw is not None else 0,
            "max_raw_count": self.max_raw,
            "min_smoothed_count": (
                self.min_smoothed if self.min_smoothed is not None else 0
            ),
            "max_smoothed_count": self.max_smoothed,
        }


@dataclass(slots=True)
class StableAdditivityDiagnostics:
    """Measure the known non-additivity of independently smoothed ROI counts."""

    samples: int = 0
    mismatch_frames: int = 0
    sum_absolute_error: int = 0
    max_absolute_error: int = 0
    min_signed_error: int | None = None
    max_signed_error: int | None = None

    def add(self, global_stable: int, component_stable_sum: int) -> int:
        error = int(component_stable_sum) - int(global_stable)
        self.samples += 1
        if error != 0:
            self.mismatch_frames += 1
        absolute = abs(error)
        self.sum_absolute_error += absolute
        self.max_absolute_error = max(self.max_absolute_error, absolute)
        self.min_signed_error = (
            error if self.min_signed_error is None else min(self.min_signed_error, error)
        )
        self.max_signed_error = (
            error if self.max_signed_error is None else max(self.max_signed_error, error)
        )
        return error

    def as_dict(self) -> dict[str, Any]:
        return {
            "samples": self.samples,
            "mismatch_frames": self.mismatch_frames,
            "mismatch_rate": (
                round(self.mismatch_frames / self.samples, 6) if self.samples else 0.0
            ),
            "mean_absolute_error_people": (
                round(self.sum_absolute_error / self.samples, 6) if self.samples else 0.0
            ),
            "max_absolute_error_people": self.max_absolute_error,
            "min_signed_error_people": self.min_signed_error or 0,
            "max_signed_error_people": self.max_signed_error or 0,
            "signed_error_definition": (
                "sum(ROI stable counts + outside stable count) - global stable count"
            ),
        }


@dataclass(slots=True)
class OpenCsvWriter:
    handle: TextIO
    writer: csv.DictWriter

    def close(self) -> None:
        if not self.handle.closed:
            self.handle.flush()
            self.handle.close()


def _open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return capture


def _open_csv_writer(path: Path | None, fieldnames: list[str]) -> OpenCsvWriter | None:
    if path is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    return OpenCsvWriter(handle=handle, writer=writer)


def _median_int(values: deque[int]) -> int:
    return int(round(statistics.median(values))) if values else 0


def _validate_output_paths(input_path: Path, output_paths: list[Path | None]) -> None:
    input_resolved = input_path.resolve()
    seen: dict[Path, str] = {}
    for index, output_path in enumerate(output_paths):
        if output_path is None:
            continue
        resolved = output_path.resolve()
        if resolved == input_resolved:
            raise ValueError(f"Input and output paths must differ: {input_path}")
        if resolved in seen:
            raise ValueError(
                f"Output paths must be unique; duplicate path at index {index}: {output_path}"
            )
        seen[resolved] = str(output_path)


def _roi_columns(
    regions: list[ROIRegion],
) -> tuple[list[str], dict[str, dict[str, str]]]:
    columns: list[str] = []
    mapping: dict[str, dict[str, str]] = {}
    for region in regions:
        raw_column = f"roi__{region.id}__raw_count"
        smoothed_column = f"roi__{region.id}__smoothed_count"
        columns.extend([raw_column, smoothed_column])
        mapping[region.id] = {"raw": raw_column, "smoothed": smoothed_column}
    return columns, mapping


def _default_detector(
    model_name: str | Path,
    *,
    conf: float,
    imgsz: int,
    device: str | None,
) -> PersonDetector:
    return UltralyticsPersonDetector(
        model_name,
        conf=conf,
        imgsz=imgsz,
        device=device,
    )


def _reset_cuda_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def _cuda_peak_memory_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return round(float(torch.cuda.max_memory_allocated()) / (1024 * 1024), 3)
    except Exception:
        return None
    return None


def _close_resources(
    *,
    capture: cv2.VideoCapture | None,
    writer: cv2.VideoWriter | None,
    frame_csv_writer: OpenCsvWriter | None,
    detection_csv_writer: OpenCsvWriter | None,
) -> None:
    if frame_csv_writer is not None:
        frame_csv_writer.close()
    if detection_csv_writer is not None:
        detection_csv_writer.close()
    if capture is not None:
        capture.release()
    if writer is not None:
        writer.release()


def _warmup_detector(
    detector: PersonDetector,
    frame: np.ndarray,
    iterations: int,
) -> dict[str, Any]:
    if iterations == 0:
        return {
            "status": "disabled",
            "requested_iterations": 0,
            "completed_iterations": 0,
            "timing_ms": summarize_durations_ms([]),
        }
    warmup = getattr(detector, "warmup", None)
    if not callable(warmup):
        return {
            "status": "skipped_detector_does_not_support_warmup",
            "requested_iterations": iterations,
            "completed_iterations": 0,
            "timing_ms": summarize_durations_ms([]),
        }
    result = warmup(frame, iterations=iterations)
    if not isinstance(result, dict):
        raise TypeError("Detector warmup() must return a dictionary.")
    return result


def _count_semantics() -> dict[str, Any]:
    return {
        "raw_count": (
            "Instantaneous number of detector outputs on the most recent inference frame."
        ),
        "smoothed_count": (
            "Median of recent processed-frame raw counts. It is a display-stability aid, "
            "not an independently validated ground-truth estimate."
        ),
        "roi_assignment": (
            "Each detection is assigned once using the bounding-box bottom-center anchor."
        ),
        "raw_roi_invariant": "sum(ROI raw counts) + outside raw count == global raw count",
        "stable_additivity": (
            "ROI and outside medians are calculated independently. Their sum can differ "
            "from the global median; the discrepancy is recorded but not displayed as an "
            "ROI total."
        ),
        "visual_overlay": (
            "ROI labels and Outside ROI show instantaneous/raw values only. Stable Total "
            "is displayed separately."
        ),
    }


def count_people_in_video(
    input_path: str | Path,
    output_path: str | Path,
    csv_path: str | Path | None = None,
    model_name: str | Path = "models/yolo11n.pt",
    conf: float = 0.35,
    imgsz: int = 640,
    device: str | None = "auto",
    process_every: int = 1,
    smoothing_window: int = 5,
    *,
    roi_config_path: str | Path | None = None,
    detections_csv_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    used_roi_config_path: str | Path | None = None,
    codec: str = "mp4v",
    draw_boxes: bool = True,
    draw_anchors: bool = True,
    max_frames: int | None = None,
    presentation_video_path: str | Path | None = None,
    ffmpeg_path: str | Path | None = None,
    h264_crf: int = 23,
    h264_preset: str = "medium",
    h264_required: bool = False,
    warmup_iterations: int = 3,
    enable_gpu_monitor: bool = True,
    gpu_monitor_interval: float = 0.5,
    experiment_id: str | None = None,
    run_label: str | None = None,
    detector: PersonDetector | None = None,
) -> dict[str, Any]:
    """Count visible people globally and by polygonal ROI.

    The original MVP's positional parameters remain compatible. New outputs are
    keyword-only so existing calls do not break.
    """
    pipeline_started = time.perf_counter()
    input_path = Path(input_path)
    output_path = Path(output_path)
    frame_csv_path = Path(csv_path) if csv_path is not None else None
    detection_path = Path(detections_csv_path) if detections_csv_path is not None else None
    metadata_output_path = Path(metadata_path) if metadata_path is not None else None
    summary_output_path = Path(summary_path) if summary_path is not None else None
    used_roi_output_path = (
        Path(used_roi_config_path) if used_roi_config_path is not None else None
    )
    presentation_output_path = (
        Path(presentation_video_path) if presentation_video_path is not None else None
    )

    if not input_path.exists():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if not (0.0 < conf <= 1.0):
        raise ValueError("conf must be in (0, 1].")
    if imgsz < 32:
        raise ValueError("imgsz must be >= 32.")
    if process_every < 1:
        raise ValueError("process_every must be >= 1.")
    if smoothing_window < 1:
        raise ValueError("smoothing_window must be >= 1.")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1 when provided.")
    if len(codec) != 4:
        raise ValueError("codec must be a four-character code such as 'mp4v' or 'MJPG'.")
    if warmup_iterations < 0:
        raise ValueError("warmup_iterations must be >= 0.")
    if gpu_monitor_interval <= 0.0:
        raise ValueError("gpu_monitor_interval must be > 0.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _validate_output_paths(
        input_path,
        [
            output_path,
            presentation_output_path,
            frame_csv_path,
            detection_path,
            metadata_output_path,
            summary_output_path,
            used_roi_output_path,
        ],
    )

    started_at = utc_now_iso()
    semantics = _count_semantics()
    metadata: dict[str, Any] = {
        "schema_version": "2.1",
        "status": "running",
        "started_at_utc": started_at,
        "experiment": {"id": experiment_id, "label": run_label},
        "input": {
            "path": str(input_path.resolve()),
            "name": input_path.name,
            "size_bytes": input_path.stat().st_size,
            "sha256": sha256_file(input_path),
        },
        "outputs": {
            "analysis_video": str(output_path.resolve()),
            "presentation_h264_video": (
                str(presentation_output_path.resolve())
                if presentation_output_path
                else None
            ),
            "frame_csv": str(frame_csv_path.resolve()) if frame_csv_path else None,
            "detections_csv": str(detection_path.resolve()) if detection_path else None,
            "metadata_json": (
                str(metadata_output_path.resolve()) if metadata_output_path else None
            ),
            "summary_json": (
                str(summary_output_path.resolve()) if summary_output_path else None
            ),
            "used_roi_config_json": (
                str(used_roi_output_path.resolve()) if used_roi_output_path else None
            ),
        },
        "settings": {
            "model_name": str(model_name),
            "confidence_threshold": conf,
            "inference_image_size": imgsz,
            "device": device,
            "process_every": process_every,
            "smoothing_window_processed_frames": smoothing_window,
            "codec": codec,
            "draw_boxes": draw_boxes,
            "draw_anchors": draw_anchors,
            "max_frames": max_frames,
            "warmup_iterations": warmup_iterations,
            "gpu_monitor_enabled": enable_gpu_monitor,
            "gpu_monitor_interval_seconds": gpu_monitor_interval,
            "presentation_h264_requested": presentation_output_path is not None,
            "h264_crf": h264_crf,
            "h264_preset": h264_preset,
            "h264_required": h264_required,
        },
        "count_semantics": semantics,
        "runtime": collect_runtime_info(),
    }

    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    frame_csv_writer: OpenCsvWriter | None = None
    detection_csv_writer: OpenCsvWriter | None = None
    gpu_monitor: NvmlGpuMonitor | None = None
    gpu_monitor_summary: dict[str, Any] | None = None
    resources_closed = False
    monitor_stopped = False

    try:
        capture = _open_video(input_path)
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps_fallback_used = not (source_fps > 0.0)
        fps = source_fps if source_fps > 0.0 else 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames_reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise RuntimeError(
                f"Invalid video resolution reported for {input_path}: {width}x{height}"
            )

        smoothing_span_seconds = round(
            max(0, smoothing_window - 1) * process_every / fps,
            6,
        )
        smoothing_nominal_coverage_seconds = round(
            smoothing_window * process_every / fps,
            6,
        )
        metadata["video"] = {
            "fps": fps,
            "fps_fallback_used": fps_fallback_used,
            "width": width,
            "height": height,
            "total_frames_reported": total_frames_reported,
            "duration_sec_reported": (
                round(total_frames_reported / fps, 3)
                if total_frames_reported > 0
                else None
            ),
        }
        metadata["settings"].update(
            {
                "smoothing_span_seconds": smoothing_span_seconds,
                "smoothing_nominal_coverage_seconds": (
                    smoothing_nominal_coverage_seconds
                ),
            }
        )

        roi_config: ROIConfig | None = None
        roi_manager: ROIManager | None = None
        if roi_config_path is not None:
            roi_config_file = Path(roi_config_path)
            roi_config = load_roi_config(roi_config_file)
            roi_manager = ROIManager(
                roi_config,
                frame_width=width,
                frame_height=height,
            )
            if used_roi_output_path is not None:
                save_roi_config(roi_config, used_roi_output_path)
            metadata["roi"] = {
                "enabled": True,
                "config_path": str(roi_config_file.resolve()),
                "config_sha256": sha256_file(roi_config_file),
                "used_config_output": (
                    str(used_roi_output_path.resolve()) if used_roi_output_path else None
                ),
                **roi_manager.metadata(),
            }
        else:
            metadata["roi"] = {
                "enabled": False,
                "config_path": None,
                "config_sha256": None,
                "used_config_output": None,
                "regions": [],
                "anchor_mode": "bottom_center",
            }

        regions = roi_manager.regions if roi_manager else []
        roi_dynamic_columns, roi_column_mapping = _roi_columns(regions)
        metadata["roi"]["csv_column_mapping"] = roi_column_mapping

        if enable_gpu_monitor and detector is None:
            monitor_index = resolve_cuda_device_index(device)
            if monitor_index is not None:
                gpu_monitor = NvmlGpuMonitor(
                    monitor_index,
                    interval_seconds=gpu_monitor_interval,
                ).start()

        detector_construction_started = time.perf_counter()
        active_detector = detector or _default_detector(
            model_name,
            conf=conf,
            imgsz=imgsz,
            device=device,
        )
        detector_construction_seconds = (
            time.perf_counter() - detector_construction_started
        )
        model_info = active_detector.model_info
        metadata["model"] = model_info

        if enable_gpu_monitor and gpu_monitor is None:
            monitor_index = resolve_cuda_device_index(
                str(model_info.get("resolved_device", "cpu"))
            )
            if monitor_index is not None:
                gpu_monitor = NvmlGpuMonitor(
                    monitor_index,
                    interval_seconds=gpu_monitor_interval,
                ).start()

        warmup_frame = np.zeros((height, width, 3), dtype=np.uint8)
        warmup_result = _warmup_detector(
            active_detector,
            warmup_frame,
            warmup_iterations,
        )
        metadata["warmup"] = warmup_result
        _reset_cuda_peak_memory()

        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(
                f"Could not create output video '{output_path}' using codec '{codec}'. "
                "Try a codec supported by the local OpenCV build."
            )

        frame_fields = [
            "frame_index",
            "timestamp_sec",
            "is_inference_frame",
            "count_status",
            "cache_source_frame_index",
            "inference_duration_ms",
            "raw_count",
            "smoothed_count",
            "outside_roi_raw_count",
            "outside_roi_smoothed_count",
            "stable_component_sum",
            "stable_additivity_error",
            *roi_dynamic_columns,
        ]
        detection_fields = [
            "frame_index",
            "timestamp_sec",
            "detection_index",
            "class_id",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "box_width",
            "box_height",
            "box_area_px2",
            "anchor_x",
            "anchor_y",
            "assignment_status",
            "assigned_roi_id",
            "assigned_roi_name",
        ]
        frame_csv_writer = _open_csv_writer(frame_csv_path, frame_fields)
        detection_csv_writer = _open_csv_writer(detection_path, detection_fields)

        recent_total: deque[int] = deque(maxlen=smoothing_window)
        recent_outside: deque[int] = deque(maxlen=smoothing_window)
        recent_by_roi: dict[str, deque[int]] = {
            region.id: deque(maxlen=smoothing_window) for region in regions
        }

        last_detections = []
        last_assignments: list[ROIRegion | None] = []
        last_raw_count = 0
        last_smoothed_count = 0
        last_outside_raw = 0
        last_outside_smoothed = 0
        last_roi_raw: dict[str, int] = {region.id: 0 for region in regions}
        last_roi_smoothed: dict[str, int] = {region.id: 0 for region in regions}
        last_inference_frame_index: int | None = None

        global_stats = RunningCountStats()
        outside_stats = RunningCountStats()
        roi_stats: dict[str, RunningCountStats] = {
            region.id: RunningCountStats() for region in regions
        }
        stable_all_frames = StableAdditivityDiagnostics()
        stable_inference_frames = StableAdditivityDiagnostics()

        frame_index = 0
        processed_frames = 0
        written_frames = 0
        inference_durations_ms: list[float] = []
        processing_loop_started = time.perf_counter()

        while True:
            if max_frames is not None and written_frames >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break

            is_inference_frame = frame_index % process_every == 0
            timestamp_sec = round(frame_index / fps, 6)
            inference_duration_ms: float | None = None

            if is_inference_frame:
                inference_start = time.perf_counter()
                current_detections = active_detector.predict(frame)
                inference_duration_ms = (time.perf_counter() - inference_start) * 1000.0
                inference_durations_ms.append(inference_duration_ms)
                processed_frames += 1
                last_inference_frame_index = frame_index

                if roi_manager is not None:
                    current_assignments = roi_manager.assignment_for_anchors(
                        detection_item.bottom_center
                        for detection_item in current_detections
                    )
                else:
                    current_assignments = [None] * len(current_detections)

                raw_count = len(current_detections)
                roi_raw_counts = {region.id: 0 for region in regions}
                outside_raw_count = 0

                for detection_index, (detection_item, assigned_region) in enumerate(
                    zip(current_detections, current_assignments, strict=True)
                ):
                    if assigned_region is None:
                        outside_raw_count += 1
                    else:
                        roi_raw_counts[assigned_region.id] += 1

                    if detection_csv_writer is not None:
                        anchor_x, anchor_y = detection_item.bottom_center
                        box_width = max(0, detection_item.x2 - detection_item.x1)
                        box_height = max(0, detection_item.y2 - detection_item.y1)
                        detection_csv_writer.writer.writerow(
                            {
                                "frame_index": frame_index,
                                "timestamp_sec": timestamp_sec,
                                "detection_index": detection_index,
                                "class_id": detection_item.class_id,
                                "confidence": round(detection_item.confidence, 6),
                                "x1": detection_item.x1,
                                "y1": detection_item.y1,
                                "x2": detection_item.x2,
                                "y2": detection_item.y2,
                                "box_width": box_width,
                                "box_height": box_height,
                                "box_area_px2": box_width * box_height,
                                "anchor_x": round(anchor_x, 3),
                                "anchor_y": round(anchor_y, 3),
                                "assignment_status": (
                                    "inside_roi" if assigned_region else "outside_roi"
                                ),
                                "assigned_roi_id": (
                                    assigned_region.id if assigned_region else ""
                                ),
                                "assigned_roi_name": (
                                    assigned_region.name if assigned_region else ""
                                ),
                            }
                        )

                if sum(roi_raw_counts.values()) + outside_raw_count != raw_count:
                    raise AssertionError("ROI assignment invariant failed.")

                recent_total.append(raw_count)
                recent_outside.append(outside_raw_count)
                for region in regions:
                    recent_by_roi[region.id].append(roi_raw_counts[region.id])

                smoothed_count = _median_int(recent_total)
                outside_smoothed_count = _median_int(recent_outside)
                roi_smoothed_counts = {
                    region.id: _median_int(recent_by_roi[region.id])
                    for region in regions
                }

                global_stats.add(raw_count, smoothed_count)
                outside_stats.add(outside_raw_count, outside_smoothed_count)
                for region in regions:
                    roi_stats[region.id].add(
                        roi_raw_counts[region.id],
                        roi_smoothed_counts[region.id],
                    )

                last_detections = current_detections
                last_assignments = current_assignments
                last_raw_count = raw_count
                last_smoothed_count = smoothed_count
                last_outside_raw = outside_raw_count
                last_outside_smoothed = outside_smoothed_count
                last_roi_raw = roi_raw_counts
                last_roi_smoothed = roi_smoothed_counts

            stable_component_sum = sum(last_roi_smoothed.values()) + last_outside_smoothed
            stable_error = stable_all_frames.add(
                last_smoothed_count,
                stable_component_sum,
            )
            if is_inference_frame:
                stable_inference_frames.add(last_smoothed_count, stable_component_sum)

            frame_row: dict[str, Any] = {
                "frame_index": frame_index,
                "timestamp_sec": timestamp_sec,
                "is_inference_frame": is_inference_frame,
                "count_status": "INFERENCE" if is_inference_frame else "CACHED",
                "cache_source_frame_index": last_inference_frame_index,
                "inference_duration_ms": (
                    round(inference_duration_ms, 3)
                    if inference_duration_ms is not None
                    else ""
                ),
                "raw_count": last_raw_count,
                "smoothed_count": last_smoothed_count,
                "outside_roi_raw_count": last_outside_raw,
                "outside_roi_smoothed_count": last_outside_smoothed,
                "stable_component_sum": stable_component_sum,
                "stable_additivity_error": stable_error,
            }
            for region in regions:
                columns = roi_column_mapping[region.id]
                frame_row[columns["raw"]] = last_roi_raw[region.id]
                frame_row[columns["smoothed"]] = last_roi_smoothed[region.id]
            if frame_csv_writer is not None:
                frame_csv_writer.writer.writerow(frame_row)

            draw_annotations(
                frame,
                detections=last_detections,
                assignments=last_assignments,
                roi_manager=roi_manager,
                raw_count=last_raw_count,
                smoothed_count=last_smoothed_count,
                roi_raw_counts=last_roi_raw,
                outside_raw_count=last_outside_raw,
                frame_index=frame_index,
                is_inference_frame=is_inference_frame,
                draw_boxes=draw_boxes,
                draw_anchors=draw_anchors,
            )
            writer.write(frame)
            written_frames += 1
            frame_index += 1

        processing_loop_seconds = time.perf_counter() - processing_loop_started
        if written_frames == 0:
            raise RuntimeError(f"No frames were decoded from video: {input_path}")

        # Finalize analysis files before computing sizes and optional H.264 export.
        _close_resources(
            capture=capture,
            writer=writer,
            frame_csv_writer=frame_csv_writer,
            detection_csv_writer=detection_csv_writer,
        )
        resources_closed = True
        capture = None
        writer = None
        frame_csv_writer = None
        detection_csv_writer = None

        analysis_elapsed_seconds = time.perf_counter() - pipeline_started
        if gpu_monitor is not None:
            gpu_monitor_summary = gpu_monitor.stop()
            monitor_stopped = True
        else:
            gpu_monitor_summary = {
                "backend": "pynvml (nvidia-ml-py direct NVML)",
                "available": False,
                "device_index": None,
                "sample_count": 0,
                "reason": (
                    "GPU monitor was disabled or the resolved detector device was not CUDA."
                ),
            }

        if presentation_output_path is not None:
            presentation_export = export_h264_presentation(
                output_path,
                presentation_output_path,
                ffmpeg_path=ffmpeg_path,
                crf=h264_crf,
                preset=h264_preset,
                required=h264_required,
            )
        else:
            presentation_export = {
                "requested": False,
                "status": "not_requested",
                "destination_path": None,
                "size_bytes": None,
                "elapsed_seconds": 0.0,
                "error": None,
            }

        pipeline_elapsed_seconds = time.perf_counter() - pipeline_started
        count_summary = global_stats.as_dict()
        inference_timing = summarize_durations_ms(inference_durations_ms)
        cuda_peak_memory = _cuda_peak_memory_mb()
        stable_diagnostics = {
            "all_output_frames": stable_all_frames.as_dict(),
            "inference_frames": stable_inference_frames.as_dict(),
            "note": semantics["stable_additivity"],
        }

        warnings: list[str] = []
        if stable_inference_frames.mismatch_frames:
            warnings.append(
                "Independent ROI median counts were non-additive on one or more frames. "
                "Only instantaneous ROI counts are displayed on video."
            )
        if presentation_export.get("status") not in {"success", "not_requested"}:
            warnings.append(str(presentation_export.get("error") or "H.264 export did not complete."))
        process_memory = gpu_monitor_summary.get("process_memory_used_mb", {})
        if isinstance(process_memory, dict) and not process_memory.get("supported", True):
            warnings.append(str(process_memory.get("note")))

        summary: dict[str, Any] = {
            "schema_version": "2.1",
            "experiment_id": experiment_id,
            "run_label": run_label,
            "input_path": str(input_path),
            "output_path": str(output_path),
            "presentation_video_path": (
                str(presentation_output_path) if presentation_output_path else None
            ),
            "frame_csv_path": str(frame_csv_path) if frame_csv_path else None,
            "detections_csv_path": str(detection_path) if detection_path else None,
            "roi_config_path": str(roi_config_path) if roi_config_path else None,
            "used_roi_config_path": (
                str(used_roi_output_path) if roi_config and used_roi_output_path else None
            ),
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames_reported": total_frames_reported,
            "total_frames": written_frames,
            "written_frames": written_frames,
            "processed_frames": processed_frames,
            "process_every": process_every,
            "smoothing_window_processed_frames": smoothing_window,
            "smoothing_span_seconds": smoothing_span_seconds,
            "smoothing_nominal_coverage_seconds": (
                smoothing_nominal_coverage_seconds
            ),
            "count_semantics": semantics,
            "counts": count_summary,
            "outside_roi_counts": outside_stats.as_dict(),
            "roi": {
                "enabled": roi_manager is not None,
                "count": len(regions),
                "regions": [
                    {
                        "id": region.id,
                        "name": region.name,
                        **roi_stats[region.id].as_dict(),
                    }
                    for region in regions
                ],
            },
            "stable_additivity_diagnostics": stable_diagnostics,
            # Compatibility fields retained from the original MVP summary.
            "average_raw_count": count_summary["average_raw_count"],
            "average_smoothed_count": count_summary["average_smoothed_count"],
            "min_raw_count": count_summary["min_raw_count"],
            "max_raw_count": count_summary["max_raw_count"],
            "min_smoothed_count": count_summary["min_smoothed_count"],
            "max_smoothed_count": count_summary["max_smoothed_count"],
            "performance": {
                "pipeline_elapsed_seconds": round(pipeline_elapsed_seconds, 3),
                "analysis_elapsed_seconds": round(analysis_elapsed_seconds, 3),
                "processing_loop_seconds": round(processing_loop_seconds, 3),
                "detector_construction_seconds": round(
                    detector_construction_seconds, 6
                ),
                "model_load_seconds": model_info.get("model_load_seconds"),
                "warmup": warmup_result,
                "inference_timing_ms": inference_timing,
                "presentation_export_seconds": presentation_export.get(
                    "elapsed_seconds"
                ),
                "analysis_end_to_end_fps": (
                    round(written_frames / analysis_elapsed_seconds, 3)
                    if analysis_elapsed_seconds
                    else None
                ),
                "processing_loop_fps": (
                    round(written_frames / processing_loop_seconds, 3)
                    if processing_loop_seconds
                    else None
                ),
                "pipeline_end_to_end_fps": (
                    round(written_frames / pipeline_elapsed_seconds, 3)
                    if pipeline_elapsed_seconds
                    else None
                ),
                # Compatibility aliases used by v2.0 result parsers.
                "elapsed_seconds": round(analysis_elapsed_seconds, 3),
                "end_to_end_fps": (
                    round(written_frames / analysis_elapsed_seconds, 3)
                    if analysis_elapsed_seconds
                    else None
                ),
                "total_inference_seconds": (
                    round(inference_timing["total_ms"] / 1000.0, 3)
                    if inference_timing["samples"]
                    else 0.0
                ),
                "average_inference_ms": inference_timing["mean_ms"],
                "inference_frames_per_second": inference_timing[
                    "frames_per_second_from_mean"
                ],
                "cuda_peak_memory_allocated_mb": cuda_peak_memory,
                "cuda_peak_memory_mb": cuda_peak_memory,
                "gpu_monitor": gpu_monitor_summary,
            },
            "presentation_export": presentation_export,
            "output_sizes_bytes": {
                "analysis_video": (
                    output_path.stat().st_size if output_path.exists() else None
                ),
                "presentation_video": (
                    presentation_output_path.stat().st_size
                    if presentation_output_path and presentation_output_path.exists()
                    else None
                ),
                "frame_csv": (
                    frame_csv_path.stat().st_size
                    if frame_csv_path and frame_csv_path.exists()
                    else None
                ),
                "detections_csv": (
                    detection_path.stat().st_size
                    if detection_path and detection_path.exists()
                    else None
                ),
                "used_roi_config": (
                    used_roi_output_path.stat().st_size
                    if roi_config
                    and used_roi_output_path
                    and used_roi_output_path.exists()
                    else None
                ),
            },
            "warnings": warnings,
        }

        metadata.update(
            {
                "status": "success",
                "completed_at_utc": utc_now_iso(),
                "presentation_export": presentation_export,
                "summary": summary,
            }
        )
        if summary_output_path is not None:
            write_json(summary_output_path, summary)
        if metadata_output_path is not None:
            write_json(metadata_output_path, metadata)
        return summary

    except Exception as exc:
        if not resources_closed:
            _close_resources(
                capture=capture,
                writer=writer,
                frame_csv_writer=frame_csv_writer,
                detection_csv_writer=detection_csv_writer,
            )
            resources_closed = True
        if gpu_monitor is not None and not monitor_stopped:
            try:
                gpu_monitor_summary = gpu_monitor.stop()
                monitor_stopped = True
            except Exception as monitor_exc:
                gpu_monitor_summary = {
                    "available": False,
                    "error": f"{type(monitor_exc).__name__}: {monitor_exc}",
                }
        metadata.update(
            {
                "status": "failed",
                "completed_at_utc": utc_now_iso(),
                "gpu_monitor": gpu_monitor_summary,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }
        )
        if metadata_output_path is not None:
            write_json(metadata_output_path, metadata)
        raise
    finally:
        if not resources_closed:
            _close_resources(
                capture=capture,
                writer=writer,
                frame_csv_writer=frame_csv_writer,
                detection_csv_writer=detection_csv_writer,
            )
        if gpu_monitor is not None and not monitor_stopped:
            try:
                gpu_monitor.stop()
            except Exception:
                pass
