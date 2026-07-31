from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.v2_3_site_profile import update_site_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the manual V2.3 camera/site preflight review.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--camera-fixed", choices=["yes", "no"], required=True)
    parser.add_argument("--ground-boundaries-visible", choices=["yes", "no"], required=True)
    parser.add_argument("--roi-covered", choices=["yes", "no"], required=True)
    parser.add_argument("--privacy-plan-confirmed", choices=["yes", "no"], required=True)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    answers = {
        "camera_fixed": args.camera_fixed == "yes",
        "ground_boundaries_visible": args.ground_boundaries_visible == "yes",
        "roi_covered": args.roi_covered == "yes",
        "privacy_plan_confirmed": args.privacy_plan_confirmed == "yes",
        "notes": args.notes,
    }
    passed = all(value for key, value in answers.items() if key != "notes")
    profile_path = Path(args.profile).expanduser().resolve()
    profile = update_site_profile(
        profile_path,
        gates={"manual_camera_stability_review": "passed" if passed else "failed"},
        status="manual_preflight_confirmed" if passed else "manual_preflight_failed",
    )
    profile["manual_preflight_review"] = answers
    # Use the normal updater once more so revision/timestamp remain consistent.
    from core.v2_3_site_profile import save_site_profile

    save_site_profile(profile_path, profile)
    print(json.dumps({"status": "passed" if passed else "failed", "answers": answers, "profile": str(profile_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
