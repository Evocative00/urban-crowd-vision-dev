"""V2.3 site/camera profile schema and workspace helpers.

The site profile is deliberately separate from model code.  A frozen Mixkit
baseline can seed a field trial, but every physical camera/site must have its
own video quality, ROI, calibration, and validation artifacts.
"""

from __future__ import annotations

import json
import re
import shutil
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runtime_info import sha256_file, write_json


SITE_PROFILE_SCHEMA_VERSION = "2.3-site-profile-1.0"
SITE_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{1,63}$")
SITE_ROLES = {"quantitative_validation", "seongsu_alley", "stress_test", "other"}
TARGET_GRADES = {"A", "B", "C", "D"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_site_id(site_id: str) -> str:
    value = str(site_id).strip()
    if not SITE_ID_PATTERN.fullmatch(value):
        raise ValueError(
            "site_id must start with an ASCII letter and contain only letters, "
            "numbers, '_' or '-' (2-64 characters)."
        )
    return value


def _relative_or_absolute(path: Path, project_root: Path) -> tuple[str, str]:
    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(project_root.resolve())), "project_relative"
    except ValueError:
        return str(resolved), "absolute"


def resolve_profile_path(value: str | Path | None, *, project_root: Path) -> Path | None:
    if value in (None, ""):
        return None
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.expanduser().resolve()


def default_capture_plan() -> dict[str, Any]:
    return {
        "device_model": "iPhone 14 Pro Max 128GB",
        "target_resolution": {"width": 3840, "height": 2160, "orientation": "landscape"},
        "target_fps": 30.0,
        "target_codec": "H.264/AVC",
        "target_color": "SDR/BT.709",
        "target_mode": "standard_video",
        "target_lens": "rear_main_1x",
        "digital_zoom_allowed": False,
        "hdr_allowed": False,
        "mount": "fixed_tripod_or_rigid_mount",
        "target_duration_sec": {"minimum": 30.0, "maximum": 60.0},
    }


def default_analysis_baseline() -> dict[str, Any]:
    return {
        "name": "mixkit_crossing_frozen_baseline_v1",
        "model_path": "models/yolo11s.pt",
        "model_family": "YOLO11s",
        "inference_image_size": 1280,
        "confidence_threshold": 0.15,
        "origin": "Mixkit 24-frame manual-ground-truth stress evaluation",
        "scope": "initial_field_preflight_only",
        "requires_site_specific_revalidation": True,
        "must_not_be_claimed_as_universal": True,
    }


def site_workspace(root: str | Path, site_id: str) -> Path:
    return Path(root) / validate_site_id(site_id)


def ensure_site_workspace(root: str | Path, site_id: str) -> dict[str, Path]:
    workspace = site_workspace(root, site_id)
    paths = {
        "workspace": workspace,
        "videos": workspace / "videos",
        "qc": workspace / "qc",
        "roi": workspace / "roi",
        "calibration": workspace / "calibration",
        "person_scale": workspace / "person_scale",
        "analysis": workspace / "analysis",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def build_site_profile(
    *,
    project_root: str | Path,
    workspace_root: str | Path,
    site_id: str,
    site_name: str,
    role: str,
    target_grade: str = "B",
    aoi: str | None = None,
    location_description: str | None = None,
    video_path: str | Path | None = None,
    copy_video: bool = False,
    notes: str | None = None,
) -> tuple[dict[str, Any], Path]:
    project = Path(project_root).resolve()
    workspace_root_path = Path(workspace_root)
    if not workspace_root_path.is_absolute():
        workspace_root_path = project / workspace_root_path
    site_id = validate_site_id(site_id)
    if role not in SITE_ROLES:
        raise ValueError(f"Unsupported role: {role}. Choices: {sorted(SITE_ROLES)}")
    target_grade = target_grade.upper()
    if target_grade not in TARGET_GRADES:
        raise ValueError(f"target_grade must be one of {sorted(TARGET_GRADES)}")
    if not str(site_name).strip():
        raise ValueError("site_name cannot be empty.")

    paths = ensure_site_workspace(workspace_root_path, site_id)
    now = utc_now_iso()

    source_video: dict[str, Any] = {
        "path": None,
        "path_type": None,
        "exists": False,
        "sha256": None,
        "size_bytes": None,
        "copied_into_workspace": False,
    }
    if video_path:
        source = Path(video_path).expanduser()
        if not source.is_absolute():
            source = (project / source).resolve()
        else:
            source = source.resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Trial video not found: {source}")
        if copy_video:
            destination = paths["videos"] / source.name
            if destination.resolve() != source.resolve():
                shutil.copy2(source, destination)
            source = destination.resolve()
        stored_path, path_type = _relative_or_absolute(source, project)
        source_video.update(
            {
                "path": stored_path,
                "path_type": path_type,
                "exists": True,
                "sha256": sha256_file(source),
                "size_bytes": source.stat().st_size,
                "copied_into_workspace": bool(copy_video),
            }
        )

    workspace_stored, workspace_path_type = _relative_or_absolute(paths["workspace"], project)
    profile: dict[str, Any] = {
        "schema_version": SITE_PROFILE_SCHEMA_VERSION,
        "profile_revision": 1,
        "created_at_utc": now,
        "updated_at_utc": now,
        "project_root_hint": str(project),
        "workspace": {
            "path": workspace_stored,
            "path_type": workspace_path_type,
        },
        "site": {
            "id": site_id,
            "name": str(site_name).strip(),
            "role": role,
            "aoi": (aoi or None),
            "location_description": (location_description or "").strip(),
            "notes": (notes or "").strip(),
        },
        "research_scope": {
            "identity_recognition": False,
            "face_recognition": False,
            "external_share_face_blur_required": True,
            "primary_outputs": [
                "anonymous_person_count",
                "roi_count",
                "time_series",
                "conditional_spatial_density",
                "basic_entry_exit_after_tracking_gate",
            ],
        },
        "capture_plan": default_capture_plan(),
        "source_video": source_video,
        "analysis_baseline": default_analysis_baseline(),
        "spatial_plan": {
            "target_grade": target_grade,
            "current_grade": "D",
            "grade_definition": {
                "A": "field-measured scale and validated control points",
                "B": "credible map/orthophoto scale plus video-map control points",
                "C": "ROI counts or approximate map area only",
                "D": "video-space counts only",
            },
            "roi_config_path": None,
            "control_points_path": None,
            "map_scale_path": None,
        },
        "artifacts": {
            "latest_video_qc_json": None,
            "latest_video_qc_report": None,
            "latest_contact_sheet": None,
            "latest_person_scale_json": None,
            "latest_person_scale_preview": None,
            "roi_config": None,
            "roi_preview": None,
            "control_points": None,
            "control_points_preview": None,
            "map_scale": None,
            "map_scale_preview": None,
        },
        "gates": {
            "video_qc": "pending",
            "manual_camera_stability_review": "pending",
            "person_scale": "pending",
            "roi": "pending",
            "control_points": "pending",
            "map_scale": "pending",
            "site_specific_detection_validation": "pending",
            "density_output": "blocked_until_spatial_grade_A_or_B",
            "tracking": "blocked_until_detection_and_roi_gates_pass",
        },
        "status": "initialized",
    }
    validate_site_profile(profile)
    profile_path = paths["workspace"] / "site_profile.json"
    write_json(profile_path, profile)
    return profile, profile_path


def validate_site_profile(profile: dict[str, Any]) -> None:
    if profile.get("schema_version") != SITE_PROFILE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported site profile schema: {profile.get('schema_version')!r}"
        )
    site = profile.get("site") or {}
    validate_site_id(str(site.get("id", "")))
    if site.get("role") not in SITE_ROLES:
        raise ValueError("Invalid site role.")
    if not str(site.get("name", "")).strip():
        raise ValueError("Site name is required.")
    spatial = profile.get("spatial_plan") or {}
    if str(spatial.get("target_grade", "")).upper() not in TARGET_GRADES:
        raise ValueError("Invalid target spatial grade.")
    baseline = profile.get("analysis_baseline") or {}
    if float(baseline.get("confidence_threshold", 0.0)) <= 0.0:
        raise ValueError("Baseline confidence must be positive.")
    capture = profile.get("capture_plan") or {}
    if float(capture.get("target_fps", 0.0)) <= 0.0:
        raise ValueError("Capture target_fps must be positive.")


def load_site_profile(path: str | Path) -> dict[str, Any]:
    profile_path = Path(path)
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Site profile JSON root must be an object.")
    validate_site_profile(data)
    return data


def save_site_profile(path: str | Path, profile: dict[str, Any]) -> Path:
    updated = deepcopy(profile)
    validate_site_profile(updated)
    updated["profile_revision"] = int(updated.get("profile_revision", 0)) + 1
    updated["updated_at_utc"] = utc_now_iso()
    write_json(path, updated)
    return Path(path)


def update_site_profile(
    path: str | Path,
    *,
    artifacts: dict[str, str | None] | None = None,
    gates: dict[str, str] | None = None,
    status: str | None = None,
    spatial_grade: str | None = None,
    spatial_paths: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    profile_path = Path(path)
    profile = load_site_profile(profile_path)
    if artifacts:
        profile.setdefault("artifacts", {}).update(artifacts)
    if gates:
        profile.setdefault("gates", {}).update(gates)
    if status:
        profile["status"] = status
    if spatial_grade:
        grade = spatial_grade.upper()
        if grade not in TARGET_GRADES:
            raise ValueError("Invalid spatial grade.")
        profile.setdefault("spatial_plan", {})["current_grade"] = grade
    if spatial_paths:
        profile.setdefault("spatial_plan", {}).update(spatial_paths)
    save_site_profile(profile_path, profile)
    return load_site_profile(profile_path)


def resolve_source_video(profile: dict[str, Any], *, project_root: str | Path) -> Path:
    source = profile.get("source_video") or {}
    raw = source.get("path")
    if not raw:
        raise ValueError("The site profile does not contain a source video path.")
    project = Path(project_root).resolve()
    path = Path(str(raw))
    if source.get("path_type") == "project_relative" or not path.is_absolute():
        path = project / path
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Source video not found: {path}")
    return path


def project_path_string(path: str | Path, *, project_root: str | Path) -> str:
    stored, _kind = _relative_or_absolute(Path(path), Path(project_root))
    return stored
