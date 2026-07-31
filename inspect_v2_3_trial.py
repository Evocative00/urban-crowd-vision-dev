from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from core.v2_3_site_profile import (
    load_site_profile,
    project_path_string,
    resolve_source_video,
    update_site_profile,
)
from core.v2_3_video_qc import run_video_qc


PROJECT_ROOT = Path(__file__).resolve().parent


def timestamp_token() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Inspect a V2.3 4K/30/H.264 field trial video.")
    parser.add_argument("--profile", required=True, help="Path to site_profile.json")
    parser.add_argument("--video", default=None, help="Optional trial-video override")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--motion-interval", type=float, default=0.5)
    parser.add_argument("--model", default=str(PROJECT_ROOT / "models" / "yolo11s.pt"))
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--detection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run provisional YOLO person-size diagnostics on sampled frames",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    if args.video:
        video = Path(args.video).expanduser().resolve()
    else:
        video = resolve_source_video(profile, project_root=PROJECT_ROOT)
    if not video.is_file():
        raise FileNotFoundError(f"Trial video not found: {video}")

    site_workspace = profile_path.parent
    output_dir = site_workspace / "qc" / f"qc_{timestamp_token()}"
    report = run_video_qc(
        video_path=video,
        output_dir=output_dir,
        sample_count=args.samples,
        motion_interval_seconds=args.motion_interval,
        detector=None,
        model_path=(args.model if args.detection else ""),
        imgsz=args.imgsz,
        confidence=args.conf,
        device=args.device,
    )
    overall = report["recording_standard"]["overall_status"]
    gate = "passed" if overall == "pass" else "review_required" if overall == "pass_with_warnings" else "failed"
    artifacts = {
        "latest_video_qc_json": project_path_string(output_dir / "video_qc.json", project_root=PROJECT_ROOT),
        "latest_video_qc_report": project_path_string(output_dir / "video_qc_report.md", project_root=PROJECT_ROOT),
        "latest_contact_sheet": project_path_string(output_dir / "contact_sheet.jpg", project_root=PROJECT_ROOT),
    }
    update_site_profile(
        profile_path,
        artifacts=artifacts,
        gates={"video_qc": gate, "manual_camera_stability_review": "pending"},
        status="trial_video_inspected",
    )
    bundle_path = output_dir / "video_qc_bundle.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file() and path != bundle_path:
                archive.write(path, arcname=str(path.relative_to(output_dir)))
    print(
        json.dumps(
            {
                "status": "success",
                "recording_standard": overall,
                "output_directory": str(output_dir.resolve()),
                "bundle": str(bundle_path.resolve()),
                "profile_updated": str(profile_path),
                "next_manual_gate": "Open contact_sheet.jpg and confirm the camera was fixed and the ground boundaries are visible.",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
