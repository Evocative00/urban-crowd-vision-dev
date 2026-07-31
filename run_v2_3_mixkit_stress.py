from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from core.runtime_info import sha256_file, write_json
from people_counter_core import count_people_in_video


PROJECT_ROOT = Path(__file__).resolve().parent
EXPECTED_CROSSING_SHA256 = "b2afbc1c08ad7c93df5559b95072dbcd88d7ac0e20c93d9284244afc96392352"


def timestamp_token() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the one-time full 594-frame Mixkit stress/demo using the frozen V2.2.3 baseline."
    )
    parser.add_argument("--input", default="data/raw_videos/crossing.mp4")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output-root", default="outputs/v2_3_mixkit_stress")
    parser.add_argument("--allow-input-mismatch", action="store_true")
    parser.add_argument("--h264-crf", type=int, default=23)
    return parser


def build_report(*, run_dir: Path, baseline: dict, summary: dict, input_sha: str) -> str:
    metrics = baseline["metrics"]
    return "\n".join(
        [
            "# V2.3 Mixkit Full Stress/Demo Run",
            "",
            f"- Baseline: `{baseline['baseline_id']}`",
            f"- Input SHA-256: `{input_sha}`",
            f"- Model: {baseline['model']['family']}",
            f"- imgsz: {baseline['model']['imgsz']}",
            f"- confidence: {baseline['model']['confidence']}",
            f"- Output directory: `{run_dir}`",
            "",
            "## Frozen 24-frame reference metrics",
            "",
            f"- MAE: {metrics['mae_people_per_frame']} people/frame",
            f"- WAPE: {metrics['wape_percent']}%",
            f"- Precision: {metrics['precision']}",
            f"- Recall: {metrics['recall']}",
            f"- F1: {metrics['f1']}",
            "",
            "## Run summary",
            "",
            f"```json\n{json.dumps(summary, ensure_ascii=False, indent=2)}\n```",
            "",
            "## Mandatory interpretation limits",
            "",
            "- This full-video output is a stress test and presentation demo, not new ground-truth evaluation.",
            "- `mixkit_scored_area` uses the Mixkit-only bottom-center y>=350 rule.",
            "- Very high-density scenes remain systematically undercounted.",
            "- Printed/displayed people can remain false positives.",
            "- The baseline must not be copied to Seongsu or campus footage without site-specific validation.",
        ]
    ) + "\n"


def main() -> None:
    args = build_parser().parse_args()
    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    input_path = input_path.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Mixkit crossing video not found: {input_path}")
    input_sha = sha256_file(input_path)
    if input_sha != EXPECTED_CROSSING_SHA256 and not args.allow_input_mismatch:
        raise RuntimeError(
            "Input SHA-256 differs from the validated crossing.mp4. "
            "Use --allow-input-mismatch only when this is intentional."
        )

    baseline_path = PROJECT_ROOT / "config" / "v2_3_mixkit_frozen_baseline.json"
    roi_path = PROJECT_ROOT / "config" / "v2_3_mixkit_y350_roi.json"
    baseline = load_json(baseline_path)
    run_id = f"mixkit_full_stress_{timestamp_token()}"
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    summary = count_people_in_video(
        input_path=input_path,
        output_path=run_dir / "analysis_result.mp4",
        csv_path=run_dir / "frame_counts.csv",
        model_name=PROJECT_ROOT / baseline["model"]["path"],
        conf=float(baseline["model"]["confidence"]),
        imgsz=int(baseline["model"]["imgsz"]),
        device=args.device,
        process_every=1,
        smoothing_window=5,
        roi_config_path=roi_path,
        detections_csv_path=run_dir / "detections.csv",
        metadata_path=run_dir / "run_metadata.json",
        summary_path=run_dir / "run_summary.json",
        used_roi_config_path=run_dir / "used_roi_config.json",
        codec="mp4v",
        draw_boxes=True,
        draw_anchors=True,
        presentation_video_path=run_dir / "presentation_h264.mp4",
        h264_crf=args.h264_crf,
        h264_preset="medium",
        h264_required=True,
        warmup_iterations=3,
        enable_gpu_monitor=True,
        gpu_monitor_interval=0.5,
        experiment_id=run_id,
        run_label="Mixkit full 594-frame stress/demo",
    )
    write_json(
        run_dir / "frozen_baseline_used.json",
        {
            **baseline,
            "input_sha256": input_sha,
            "expected_input_sha256": EXPECTED_CROSSING_SHA256,
            "full_run_role": "stress_test_and_demo_only",
        },
    )
    report_path = run_dir / "stress_test_report.md"
    report_path.write_text(
        build_report(run_dir=run_dir, baseline=baseline, summary=summary, input_sha=input_sha),
        encoding="utf-8",
    )

    metrics_bundle = run_dir / "mixkit_stress_metrics_bundle.zip"
    demo_bundle = run_dir / "mixkit_stress_demo_bundle.zip"
    metrics_include = [
        "frame_counts.csv",
        "detections.csv",
        "run_metadata.json",
        "run_summary.json",
        "used_roi_config.json",
        "frozen_baseline_used.json",
        "stress_test_report.md",
    ]
    with zipfile.ZipFile(metrics_bundle, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in metrics_include:
            path = run_dir / name
            if path.is_file():
                archive.write(path, arcname=name)
    with zipfile.ZipFile(demo_bundle, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for name in ["presentation_h264.mp4", *metrics_include]:
            path = run_dir / name
            if path.is_file():
                archive.write(path, arcname=name)
    print(
        json.dumps(
            {
                "status": "success",
                "run_directory": str(run_dir.resolve()),
                "presentation_video": str((run_dir / 'presentation_h264.mp4').resolve()),
                "upload_metrics_bundle": str(metrics_bundle.resolve()),
                "demo_bundle": str(demo_bundle.resolve()),
                "analysis_video_kept_local": str((run_dir / 'analysis_result.mp4').resolve()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
