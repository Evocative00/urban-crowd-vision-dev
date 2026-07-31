from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.experiment_utils import (
    build_experiment_id,
    create_unique_directory,
    default_artifact_paths,
)
from people_counter_core import count_people_in_video


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "YOLO person counting with multiple polygonal ROIs, unique experiment "
            "directories, performance telemetry, and optional H.264 export."
        )
    )
    parser.add_argument("--input", "-i", required=True, help="Input video path")
    parser.add_argument(
        "--output-root",
        "--output-dir",
        dest="output_root",
        default="outputs/runs",
        help="Root directory; a unique experiment subdirectory is created",
    )
    parser.add_argument("--run-id", default=None, help="Optional preferred experiment ID")
    parser.add_argument("--run-label", default=None, help="Human-readable run label")
    parser.add_argument("--output", "-o", default=None, help="Annotated analysis video path")
    parser.add_argument("--csv", default=None, help="Frame-level count CSV path")
    parser.add_argument(
        "--detections-csv",
        default=None,
        help="Detection-level CSV path",
    )
    parser.add_argument("--metadata", default=None, help="Run metadata JSON path")
    parser.add_argument("--summary", default=None, help="Run summary JSON path")
    parser.add_argument(
        "--used-roi-config",
        default=None,
        help="Copy of the exact ROI JSON used for this run",
    )
    parser.add_argument(
        "--roi-config",
        default=None,
        help="Polygon ROI JSON created by create_roi.py",
    )
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "yolo11n.pt"),
        help="Local YOLO model path",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Detection confidence threshold",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--device",
        default="auto",
        help=(
            "Device: auto, cpu, 0, 1, cuda:0, or mps. Explicit GPU requests fail "
            "instead of silently falling back."
        ),
    )
    parser.add_argument(
        "--process-every",
        type=int,
        default=1,
        help="Run inference every Nth frame",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=5,
        help="Median window measured in processed frames",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC analysis-video codec, e.g. mp4v or MJPG",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional debug limit")
    parser.add_argument("--no-boxes", action="store_true", help="Do not draw person boxes")
    parser.add_argument(
        "--no-anchors",
        action="store_true",
        help="Do not draw bottom-center anchor points",
    )
    parser.add_argument(
        "--presentation-h264",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Create a browser-friendly H.264 copy using system FFmpeg or the bundled imageio-ffmpeg binary",
    )
    parser.add_argument(
        "--presentation-output",
        default=None,
        help="Optional explicit H.264 output path",
    )
    parser.add_argument("--ffmpeg", default=None, help="Optional explicit FFmpeg path")
    parser.add_argument("--h264-crf", type=int, default=23)
    parser.add_argument("--h264-preset", default="medium")
    parser.add_argument(
        "--warmup-iterations",
        type=int,
        default=3,
        help="Uncounted predictions before benchmark timing",
    )
    parser.add_argument(
        "--gpu-monitor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sample low-overhead GPU telemetry through direct NVML (nvidia-ml-py)",
    )
    parser.add_argument(
        "--gpu-monitor-interval",
        type=float,
        default=0.5,
        help="GPU telemetry sampling interval in seconds",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    preferred_id = args.run_id or build_experiment_id(
        model_name=args.model,
        imgsz=args.imgsz,
        confidence=args.conf,
        max_frames=args.max_frames,
        label=args.run_label,
    )
    run_directory = create_unique_directory(args.output_root, preferred_id)
    artifacts = default_artifact_paths(run_directory)

    presentation_path = None
    if args.presentation_h264:
        presentation_path = Path(args.presentation_output or artifacts["presentation_video"])

    summary = count_people_in_video(
        input_path=args.input,
        output_path=args.output or artifacts["analysis_video"],
        csv_path=args.csv or artifacts["frame_csv"],
        model_name=args.model,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        process_every=args.process_every,
        smoothing_window=args.smoothing_window,
        roi_config_path=args.roi_config,
        detections_csv_path=args.detections_csv or artifacts["detections_csv"],
        metadata_path=args.metadata or artifacts["metadata"],
        summary_path=args.summary or artifacts["summary"],
        used_roi_config_path=(
            (args.used_roi_config or artifacts["used_roi"])
            if args.roi_config
            else None
        ),
        codec=args.codec,
        draw_boxes=not args.no_boxes,
        draw_anchors=not args.no_anchors,
        max_frames=args.max_frames,
        presentation_video_path=presentation_path,
        ffmpeg_path=args.ffmpeg,
        h264_crf=args.h264_crf,
        h264_preset=args.h264_preset,
        warmup_iterations=args.warmup_iterations,
        enable_gpu_monitor=args.gpu_monitor,
        gpu_monitor_interval=args.gpu_monitor_interval,
        experiment_id=run_directory.name,
        run_label=args.run_label,
    )
    print(
        json.dumps(
            {
                "run_directory": str(run_directory.resolve()),
                "summary": summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
