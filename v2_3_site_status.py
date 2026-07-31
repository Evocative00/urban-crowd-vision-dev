from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from core.runtime_info import write_json
from core.v2_3_calibration import provisional_spatial_grade
from core.v2_3_site_profile import load_site_profile, resolve_profile_path


PROJECT_ROOT = Path(__file__).resolve().parent


def _exists(value: str | None) -> bool:
    path = resolve_profile_path(value, project_root=PROJECT_ROOT)
    return bool(path and path.is_file())


def derive_status(profile: dict[str, Any]) -> dict[str, Any]:
    artifacts = profile.get("artifacts") or {}
    gates = profile.get("gates") or {}
    has_qc = _exists(artifacts.get("latest_video_qc_json"))
    has_roi = _exists(artifacts.get("roi_config"))
    has_control = _exists(artifacts.get("control_points"))
    has_scale = _exists(artifacts.get("map_scale"))
    has_person_scale = _exists(artifacts.get("latest_person_scale_json"))

    map_scale_payload = None
    if has_scale:
        path = resolve_profile_path(artifacts.get("map_scale"), project_root=PROJECT_ROOT)
        try:
            map_scale_payload = json.loads(path.read_text(encoding="utf-8")) if path else None
        except Exception:
            map_scale_payload = None
    grade = provisional_spatial_grade(
        has_roi=has_roi,
        has_control_points=has_control,
        map_scale=map_scale_payload,
    )
    video_gate = gates.get("video_qc", "pending")
    manual_review_passed = gates.get("manual_camera_stability_review") == "passed"
    ready_detection = (
        has_qc
        and video_gate not in {"failed", "pending"}
        and manual_review_passed
        and has_person_scale
        and has_roi
    )
    ready_projection = ready_detection and has_control
    ready_density = ready_projection and has_scale and grade in {"A", "B"}
    ready_tracking = ready_detection and gates.get("site_specific_detection_validation") == "passed"
    return {
        "site_id": profile["site"]["id"],
        "site_name": profile["site"]["name"],
        "role": profile["site"]["role"],
        "current_spatial_grade": grade,
        "artifacts_present": {
            "video_qc": has_qc,
            "manual_person_scale": has_person_scale,
            "roi": has_roi,
            "control_points": has_control,
            "map_scale": has_scale,
        },
        "readiness": {
            "ready_for_detection_poc": ready_detection,
            "ready_for_map_projection": ready_projection,
            "ready_for_density_estimate": ready_density,
            "ready_for_basic_tracking": ready_tracking,
        },
        "remaining_gates": [
            name
            for name, passed in {
                "video_qc": has_qc and video_gate not in {"failed", "pending"},
                "manual_camera_stability_review": gates.get("manual_camera_stability_review") == "passed",
                "person_scale": has_person_scale,
                "roi": has_roi,
                "control_points": has_control,
                "map_scale": has_scale,
                "site_specific_detection_validation": gates.get("site_specific_detection_validation") == "passed",
            }.items()
            if not passed
        ],
        "interpretation": {
            "A": "Field-measured scale and validated control points",
            "B": "Map-derived scale and video-map control points; report as estimated density",
            "C": "ROI counts/relative density only",
            "D": "Video-space counts only",
        }[grade],
    }


def to_markdown(status: dict[str, Any]) -> str:
    lines = [
        "# V2.3 Site Status",
        "",
        f"- Site: **{status['site_name']}** (`{status['site_id']}`)",
        f"- Role: `{status['role']}`",
        f"- Spatial grade: **{status['current_spatial_grade']}**",
        f"- Interpretation: {status['interpretation']}",
        "",
        "## Readiness",
        "",
    ]
    for name, value in status["readiness"].items():
        lines.append(f"- {name}: **{value}**")
    lines.extend(["", "## Remaining gates", ""])
    lines.extend(f"- {item}" for item in status["remaining_gates"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Show V2.3 per-site readiness and spatial grade.")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--write", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    profile_path = Path(args.profile).expanduser().resolve()
    profile = load_site_profile(profile_path)
    status = derive_status(profile)
    if args.write:
        write_json(profile_path.parent / "site_status.json", status)
        (profile_path.parent / "site_status.md").write_text(to_markdown(status), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
