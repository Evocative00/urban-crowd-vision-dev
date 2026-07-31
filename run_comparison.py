"""Run the approved 60-frame model/input-size comparison matrix."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any

import cv2

from core.experiment_utils import (
    confidence_token,
    create_unique_directory,
    default_artifact_paths,
    sanitize_token,
    timestamp_token,
)
from core.performance import summarize_numeric
from core.runtime_info import sha256_file, utc_now_iso, write_json
from core.unicode_image_io import write_image
from people_counter_core import count_people_in_video


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_MATRIX = [
    {"label": "A", "model": "yolo11n.pt", "imgsz": 640},
    {"label": "B", "model": "yolo11n.pt", "imgsz": 960},
    {"label": "C", "model": "yolo11n.pt", "imgsz": 1280},
    {"label": "D", "model": "yolo11s.pt", "imgsz": 1280},
]


def _parse_labels(value: str) -> set[str]:
    labels = {item.strip().upper() for item in value.split(",") if item.strip()}
    valid = {item["label"] for item in DEFAULT_MATRIX}
    unknown = labels - valid
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown experiment labels: {', '.join(sorted(unknown))}. Valid: A,B,C,D"
        )
    return labels or valid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compare YOLO11n 640/960/1280 and YOLO11s 1280 on the same first frames. "
            "This measures detection yield and speed; it does not establish accuracy "
            "without manual ground truth."
        )
    )
    parser.add_argument(
        "--input",
        default="data/raw_videos/crossing.mp4",
        help="Input video path",
    )
    parser.add_argument(
        "--roi-config",
        default=str(PROJECT_ROOT / "config" / "roi_crossing_example.json"),
        help="ROI JSON shared by every experiment",
    )
    parser.add_argument("--device", default="0", help="CUDA device such as 0 or cuda:0")
    parser.add_argument("--frames", type=int, default=60, help="Frames per experiment")
    parser.add_argument("--conf", type=float, default=0.35, help="Shared confidence threshold")
    parser.add_argument(
        "--smoothing-window", type=int, default=5, help="Shared median window"
    )
    parser.add_argument(
        "--warmup-iterations", type=int, default=3, help="Uncounted warmup predictions"
    )
    parser.add_argument(
        "--gpu-monitor-interval",
        type=float,
        default=0.5,
        help="Direct NVML sampling interval in seconds",
    )
    parser.add_argument(
        "--output-root",
        default="outputs/comparisons",
        help="Root directory for unique comparison runs",
    )
    parser.add_argument(
        "--comparison-id",
        default=None,
        help="Optional base ID; a numeric suffix is added if it already exists",
    )
    parser.add_argument(
        "--only",
        type=_parse_labels,
        default={"A", "B", "C", "D"},
        help="Comma-separated subset, e.g. B,C,D",
    )
    parser.add_argument(
        "--presentation-h264",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create H.264 preview videos using system FFmpeg or the bundled imageio-ffmpeg binary",
    )
    parser.add_argument("--ffmpeg", default=None, help="Optional explicit FFmpeg path")
    parser.add_argument("--h264-crf", type=int, default=23)
    parser.add_argument("--h264-preset", default="medium")
    parser.add_argument(
        "--include-analysis-videos",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include large mp4v analysis videos in the upload bundle",
    )
    parser.add_argument(
        "--continue-on-error",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continue remaining experiments if one configuration fails",
    )
    return parser


def _extract_keyframes(
    video_path: Path,
    output_directory: Path,
    frame_indices: list[int],
) -> list[Path]:
    output_directory.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return []
    saved: list[Path] = []
    try:
        for frame_index in sorted(set(max(0, index) for index in frame_indices)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            output_path = output_directory / f"frame_{frame_index:04d}.jpg"
            if write_image(output_path, frame):
                saved.append(output_path)
    finally:
        capture.release()
    return saved


def _detection_metrics(path: Path) -> dict[str, Any]:
    confidences: list[float] = []
    heights: list[float] = []
    if not path.is_file():
        return {
            "detection_rows": 0,
            "confidence": summarize_numeric([]),
            "box_height_px": summarize_numeric([]),
            "box_height_lt_32": 0,
            "box_height_lt_64": 0,
        }
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                confidences.append(float(row["confidence"]))
                heights.append(float(row["box_height"]))
            except (KeyError, TypeError, ValueError):
                continue
    return {
        "detection_rows": len(confidences),
        "confidence": summarize_numeric(confidences),
        "box_height_px": summarize_numeric(heights),
        "box_height_lt_32": sum(height < 32 for height in heights),
        "box_height_lt_64": sum(height < 64 for height in heights),
    }


def _nested(mapping: dict[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _comparison_row(
    *,
    label: str,
    model_path: Path,
    imgsz: int,
    conf: float,
    run_directory: Path,
    summary: dict[str, Any],
    detection_metrics: dict[str, Any],
) -> dict[str, Any]:
    performance = summary.get("performance", {})
    monitor = performance.get("gpu_monitor", {}) if isinstance(performance, dict) else {}
    row: dict[str, Any] = {
        "status": "success",
        "label": label,
        "model": model_path.name,
        "model_sha256": sha256_file(model_path),
        "imgsz": imgsz,
        "conf": conf,
        "frames": summary.get("written_frames"),
        "run_directory": str(run_directory),
        "average_raw_count": summary.get("average_raw_count"),
        "max_raw_count": summary.get("max_raw_count"),
        "total_detection_rows": detection_metrics["detection_rows"],
        "average_confidence": _nested(detection_metrics, "confidence", "mean"),
        "median_confidence": _nested(detection_metrics, "confidence", "p50"),
        "median_box_height_px": _nested(detection_metrics, "box_height_px", "p50"),
        "p95_box_height_px": _nested(detection_metrics, "box_height_px", "p95"),
        "box_height_lt_32": detection_metrics["box_height_lt_32"],
        "box_height_lt_64": detection_metrics["box_height_lt_64"],
        "model_load_seconds": performance.get("model_load_seconds"),
        "warmup_mean_ms": _nested(performance, "warmup", "timing_ms", "mean_ms"),
        "inference_mean_ms": _nested(
            performance, "inference_timing_ms", "mean_ms"
        ),
        "inference_p50_ms": _nested(
            performance, "inference_timing_ms", "p50_ms"
        ),
        "inference_p95_ms": _nested(
            performance, "inference_timing_ms", "p95_ms"
        ),
        "inference_fps": _nested(
            performance, "inference_timing_ms", "frames_per_second_from_mean"
        ),
        "analysis_end_to_end_fps": performance.get("analysis_end_to_end_fps"),
        "processing_loop_fps": performance.get("processing_loop_fps"),
        "torch_cuda_peak_allocated_mb": performance.get(
            "cuda_peak_memory_allocated_mb"
        ),
        "process_vram_peak_mb": _nested(
            monitor, "process_memory_used_mb", "max"
        ),
        "process_vram_supported": _nested(
            monitor, "process_memory_used_mb", "supported"
        ),
        "device_vram_peak_mb": _nested(monitor, "device_memory_used_mb", "max"),
        "device_vram_peak_delta_mb": _nested(
            monitor, "device_memory_used_mb", "peak_delta_from_start_mb"
        ),
        "gpu_utilization_mean_percent": _nested(
            monitor, "gpu_utilization_percent", "mean"
        ),
        "gpu_utilization_max_percent": _nested(
            monitor, "gpu_utilization_percent", "max"
        ),
        "gpu_temperature_max_c": _nested(monitor, "temperature_c", "max"),
        "analysis_video_bytes": _nested(summary, "output_sizes_bytes", "analysis_video"),
        "presentation_video_bytes": _nested(
            summary, "output_sizes_bytes", "presentation_video"
        ),
        "presentation_status": _nested(summary, "presentation_export", "status"),
        "stable_mismatch_frames": _nested(
            summary,
            "stable_additivity_diagnostics",
            "inference_frames",
            "mismatch_frames",
        ),
    }
    for region in summary.get("roi", {}).get("regions", []):
        region_id = sanitize_token(str(region.get("id", "roi"))).replace("-", "_")
        row[f"roi_{region_id}_avg_raw"] = region.get("average_raw_count")
        row[f"roi_{region_id}_max_raw"] = region.get("max_raw_count")
    return row


def _write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _markdown_report(
    comparison_id: str,
    rows: list[dict[str, Any]],
    plan: dict[str, Any],
) -> str:
    lines = [
        f"# 60-frame comparison: {comparison_id}",
        "",
        "> This comparison measures detector output and processing performance. A larger "
        "detected count can indicate improved recall, additional false positives, or both. "
        "Do not label any configuration as the most accurate until manual ground truth is "
        "available.",
        "",
        f"- Input: `{plan['input']['path']}`",
        f"- Frames per experiment: {plan['frames']}",
        f"- Confidence threshold: {plan['confidence_threshold']}",
        f"- Device: `{plan['device']}`",
        "",
        "| Label | Model | imgsz | Avg detected | Max detected | Inference mean ms | P95 ms | Inference FPS | Analysis FPS | Process VRAM peak MB | H.264 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row.get("status") != "success":
            lines.append(
                f"| {row.get('label')} | {row.get('model')} | {row.get('imgsz')} | ERROR |  |  |  |  |  |  | {row.get('error', '')} |"
            )
            continue
        lines.append(
            "| {label} | {model} | {imgsz} | {average_raw_count} | {max_raw_count} | "
            "{inference_mean_ms} | {inference_p95_ms} | {inference_fps} | "
            "{analysis_end_to_end_fps} | {process_vram_peak_mb} | {presentation_status} |".format(
                **{key: row.get(key, "") for key in row}
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation rules",
            "",
            "1. Compare keyframes for missed distant pedestrians and obvious false positives.",
            "2. Use detected-count differences only as a screening signal, not accuracy.",
            "3. Create manual ground truth on selected frames before choosing the final model, image size, or confidence threshold.",
            "4. ROI labels in V2.1 show instantaneous counts only; Stable Total is a separate median display value.",
            "",
        ]
    )
    return "\n".join(lines)



def _write_frame_count_comparison(
    comparison_directory: Path,
    rows: list[dict[str, Any]],
) -> Path:
    """Merge per-run global frame counts into one A-D comparison CSV."""
    destination = comparison_directory / "frame_count_comparison.csv"
    merged: dict[int, dict[str, Any]] = {}
    successful_labels: list[str] = []

    for row in rows:
        if row.get("status") != "success":
            continue
        label = str(row.get("label", "")).strip().upper()
        if not label:
            continue
        frame_csv = Path(str(row.get("run_directory"))) / "frame_counts.csv"
        if not frame_csv.is_file():
            continue
        successful_labels.append(label)
        with frame_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            for source_row in csv.DictReader(handle):
                try:
                    frame_index = int(source_row["frame_index"])
                except (KeyError, TypeError, ValueError):
                    continue
                target = merged.setdefault(frame_index, {"frame_index": frame_index})
                if "timestamp_sec" in source_row and "timestamp_sec" not in target:
                    target["timestamp_sec"] = source_row.get("timestamp_sec", "")
                target[f"{label}_raw_count"] = source_row.get("raw_count", "")
                target[f"{label}_smoothed_count"] = source_row.get("smoothed_count", "")

    labels = [label for label in ("A", "B", "C", "D") if label in successful_labels]
    fieldnames = ["frame_index", "timestamp_sec"]
    for label in labels:
        fieldnames.extend([f"{label}_raw_count", f"{label}_smoothed_count"])
    if "A" in labels:
        for label in labels:
            if label != "A":
                fieldnames.append(f"{label}_minus_A_raw_count")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for frame_index in sorted(merged):
            target = merged[frame_index]
            if "A" in labels:
                try:
                    a_raw = int(float(target.get("A_raw_count", "")))
                except (TypeError, ValueError):
                    a_raw = None
                if a_raw is not None:
                    for label in labels:
                        if label == "A":
                            continue
                        try:
                            other = int(float(target.get(f"{label}_raw_count", "")))
                        except (TypeError, ValueError):
                            continue
                        target[f"{label}_minus_A_raw_count"] = other - a_raw
            writer.writerow(target)
    return destination

def _build_upload_bundle(
    comparison_directory: Path,
    *,
    include_analysis_videos: bool,
) -> Path:
    bundle_path = comparison_directory / "comparison_bundle.zip"
    fixed_names = {
        "comparison_plan.json",
        "comparison_summary.json",
        "comparison_summary.csv",
        "comparison_report.md",
        "frame_count_comparison.csv",
        "UPLOAD_README.txt",
    }
    per_run_names = {
        "run_metadata.json",
        "run_summary.json",
        "frame_counts.csv",
        "detections.csv",
        "used_roi_config.json",
        "error.json",
        "presentation_h264.mp4",
    }
    if include_analysis_videos:
        per_run_names.add("analysis_result.mp4")

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(comparison_directory.rglob("*")):
            if not path.is_file() or path == bundle_path:
                continue
            relative = path.relative_to(comparison_directory)
            include = (
                relative.name in fixed_names
                or relative.name in per_run_names
                or "keyframes" in relative.parts
            )
            if include:
                archive.write(path, arcname=str(relative))
    return bundle_path


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    roi_path = Path(args.roi_config) if args.roi_config else None
    if not input_path.is_file():
        raise FileNotFoundError(f"Input video not found: {input_path}")
    if roi_path is not None and not roi_path.is_file():
        raise FileNotFoundError(f"ROI configuration not found: {roi_path}")
    if args.frames < 1:
        raise ValueError("--frames must be >= 1.")

    base_id = args.comparison_id or (
        f"{timestamp_token()}_{sanitize_token(input_path.stem)}_f{args.frames:04d}_"
        f"{confidence_token(args.conf)}"
    )
    comparison_directory = create_unique_directory(args.output_root, base_id)
    comparison_id = comparison_directory.name

    selected_matrix = [
        item for item in DEFAULT_MATRIX if item["label"] in args.only
    ]
    plan: dict[str, Any] = {
        "schema_version": "2.1",
        "comparison_id": comparison_id,
        "created_at_utc": utc_now_iso(),
        "input": {
            "path": str(input_path.resolve()),
            "size_bytes": input_path.stat().st_size,
            "sha256": sha256_file(input_path),
        },
        "roi_config": (
            {
                "path": str(roi_path.resolve()),
                "sha256": sha256_file(roi_path),
            }
            if roi_path
            else None
        ),
        "device": args.device,
        "frames": args.frames,
        "confidence_threshold": args.conf,
        "smoothing_window": args.smoothing_window,
        "warmup_iterations": args.warmup_iterations,
        "gpu_monitor_interval_seconds": args.gpu_monitor_interval,
        "presentation_h264": args.presentation_h264,
        "matrix": selected_matrix,
        "interpretation_warning": (
            "Detected-count and speed comparisons do not establish accuracy without "
            "manual ground truth."
        ),
    }
    write_json(comparison_directory / "comparison_plan.json", plan)

    rows: list[dict[str, Any]] = []
    for item in selected_matrix:
        label = str(item["label"])
        model_path = PROJECT_ROOT / "models" / str(item["model"])
        imgsz = int(item["imgsz"])
        run_name = f"{label}_{model_path.stem}_i{imgsz}_{confidence_token(args.conf)}"
        run_directory = comparison_directory / run_name
        run_directory.mkdir(parents=True, exist_ok=False)
        artifacts = default_artifact_paths(run_directory)

        if not model_path.is_file():
            error = f"Model not found: {model_path}"
            error_data = {"status": "failed", "error": error, "label": label}
            write_json(run_directory / "error.json", error_data)
            rows.append(
                {
                    "status": "failed",
                    "label": label,
                    "model": model_path.name,
                    "imgsz": imgsz,
                    "conf": args.conf,
                    "run_directory": str(run_directory),
                    "error": error,
                }
            )
            if not args.continue_on_error:
                break
            continue

        try:
            summary = count_people_in_video(
                input_path=input_path,
                output_path=artifacts["analysis_video"],
                csv_path=artifacts["frame_csv"],
                model_name=model_path,
                conf=args.conf,
                imgsz=imgsz,
                device=args.device,
                process_every=1,
                smoothing_window=args.smoothing_window,
                roi_config_path=roi_path,
                detections_csv_path=artifacts["detections_csv"],
                metadata_path=artifacts["metadata"],
                summary_path=artifacts["summary"],
                used_roi_config_path=(artifacts["used_roi"] if roi_path else None),
                max_frames=args.frames,
                presentation_video_path=(
                    artifacts["presentation_video"]
                    if args.presentation_h264
                    else None
                ),
                ffmpeg_path=args.ffmpeg,
                h264_crf=args.h264_crf,
                h264_preset=args.h264_preset,
                warmup_iterations=args.warmup_iterations,
                enable_gpu_monitor=True,
                gpu_monitor_interval=args.gpu_monitor_interval,
                experiment_id=f"{comparison_id}_{label}",
                run_label=(
                    f"{label}: {model_path.stem}, imgsz={imgsz}, conf={args.conf:.2f}"
                ),
            )
            written_frames = int(summary.get("written_frames") or args.frames)
            _extract_keyframes(
                artifacts["analysis_video"],
                run_directory / "keyframes",
                [0, max(0, written_frames // 2), max(0, written_frames - 1)],
            )
            detection_metrics = _detection_metrics(artifacts["detections_csv"])
            rows.append(
                _comparison_row(
                    label=label,
                    model_path=model_path,
                    imgsz=imgsz,
                    conf=args.conf,
                    run_directory=run_directory,
                    summary=summary,
                    detection_metrics=detection_metrics,
                )
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            write_json(
                run_directory / "error.json",
                {"status": "failed", "label": label, "error": error},
            )
            rows.append(
                {
                    "status": "failed",
                    "label": label,
                    "model": model_path.name,
                    "imgsz": imgsz,
                    "conf": args.conf,
                    "run_directory": str(run_directory),
                    "error": error,
                }
            )
            if not args.continue_on_error:
                break

    summary_data = {
        "schema_version": "2.1",
        "comparison_id": comparison_id,
        "completed_at_utc": utc_now_iso(),
        "status": (
            "success"
            if rows and all(row.get("status") == "success" for row in rows)
            else "partial_or_failed"
        ),
        "interpretation_warning": plan["interpretation_warning"],
        "results": rows,
    }
    write_json(comparison_directory / "comparison_summary.json", summary_data)
    _write_rows_csv(comparison_directory / "comparison_summary.csv", rows)
    frame_comparison_path = _write_frame_count_comparison(comparison_directory, rows)
    (comparison_directory / "comparison_report.md").write_text(
        _markdown_report(comparison_id, rows, plan),
        encoding="utf-8",
    )
    (comparison_directory / "UPLOAD_README.txt").write_text(
        "Upload comparison_bundle.zip to the project chat. It contains comparison "
        "summaries, per-run logs, and representative keyframes. H.264 previews are "
        "included when FFmpeg succeeded; large analysis videos are excluded by default.\n",
        encoding="utf-8",
    )
    bundle_path = _build_upload_bundle(
        comparison_directory,
        include_analysis_videos=args.include_analysis_videos,
    )

    print(
        json.dumps(
            {
                "comparison_id": comparison_id,
                "comparison_directory": str(comparison_directory.resolve()),
                "summary_csv": str(
                    (comparison_directory / "comparison_summary.csv").resolve()
                ),
                "report": str((comparison_directory / "comparison_report.md").resolve()),
                "frame_count_comparison": str(frame_comparison_path.resolve()),
                "upload_bundle": str(bundle_path.resolve()),
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
