from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.v2_3_site_profile import (
    load_site_profile,
    project_path_string,
    resolve_source_video,
    update_site_profile,
)
from create_roi import edit_rois


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Create site-specific polygon ROIs and attach them to a V2.3 site profile.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--video", default=None)
    parser.add_argument("--names", nargs="*", default=[])
    args = parser.parse_args()

    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    video = Path(args.video).expanduser().resolve() if args.video else resolve_source_video(profile, project_root=PROJECT_ROOT)
    roi_dir = profile_path.parent / "roi"
    roi_dir.mkdir(parents=True, exist_ok=True)
    roi_path = roi_dir / "roi_config.json"
    preview_path = roi_dir / "roi_preview.jpg"
    edit_rois(video, roi_path, preview_path=preview_path, names=args.names)
    stored_roi = project_path_string(roi_path, project_root=PROJECT_ROOT)
    stored_preview = project_path_string(preview_path, project_root=PROJECT_ROOT)
    update_site_profile(
        profile_path,
        artifacts={"roi_config": stored_roi, "roi_preview": stored_preview},
        gates={"roi": "passed"},
        status="roi_ready",
        spatial_grade="C",
        spatial_paths={"roi_config_path": stored_roi},
    )
    print(json.dumps({"status": "success", "roi_config": str(roi_path), "preview": str(preview_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
