from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.v2_3_site_profile import build_site_profile


PROJECT_ROOT = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a V2.3 per-site workspace and camera/site profile."
    )
    parser.add_argument("--site-id", required=True, help="ASCII site ID, e.g. seongsu_alley_01")
    parser.add_argument("--site-name", required=True, help="Human-readable site name")
    parser.add_argument(
        "--role",
        choices=["quantitative_validation", "seongsu_alley", "stress_test", "other"],
        required=True,
    )
    parser.add_argument("--video", default=None, help="Optional 30-60 sec trial video")
    parser.add_argument("--aoi", default=None, help="AOI name, e.g. Seongsu")
    parser.add_argument("--location-description", default=None)
    parser.add_argument("--target-grade", choices=["A", "B", "C", "D"], default="B")
    parser.add_argument("--workspace-root", default="data/sites")
    parser.add_argument(
        "--copy-video",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Copy the potentially large trial video into the site workspace",
    )
    parser.add_argument("--notes", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    profile, profile_path = build_site_profile(
        project_root=PROJECT_ROOT,
        workspace_root=args.workspace_root,
        site_id=args.site_id,
        site_name=args.site_name,
        role=args.role,
        target_grade=args.target_grade,
        aoi=args.aoi,
        location_description=args.location_description,
        video_path=args.video,
        copy_video=args.copy_video,
        notes=args.notes,
    )
    print(
        json.dumps(
            {
                "status": "success",
                "profile_path": str(profile_path.resolve()),
                "workspace": profile["workspace"],
                "next_step": (
                    f"python inspect_v2_3_trial.py --profile \"{profile_path}\" --device 0"
                    if args.video
                    else "Attach a trial video path to the profile or recreate the profile with --video."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
