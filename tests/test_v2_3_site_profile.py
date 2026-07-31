from __future__ import annotations

from pathlib import Path

import pytest

from core.v2_3_site_profile import (
    build_site_profile,
    load_site_profile,
    resolve_source_video,
    update_site_profile,
    validate_site_id,
)


def test_validate_site_id() -> None:
    assert validate_site_id("seongsu_01") == "seongsu_01"
    with pytest.raises(ValueError):
        validate_site_id("성수01")
    with pytest.raises(ValueError):
        validate_site_id("1bad")


def test_build_load_and_resolve_profile(tmp_path: Path) -> None:
    video = tmp_path / "trial.mp4"
    video.write_bytes(b"trial-video")
    profile, path = build_site_profile(
        project_root=tmp_path,
        workspace_root="data/sites",
        site_id="site_01",
        site_name="Test Site",
        role="quantitative_validation",
        target_grade="B",
        aoi="Seongsu",
        video_path=video,
    )
    assert path.is_file()
    assert profile["analysis_baseline"]["confidence_threshold"] == 0.15
    loaded = load_site_profile(path)
    assert loaded["site"]["id"] == "site_01"
    assert resolve_source_video(loaded, project_root=tmp_path) == video.resolve()


def test_update_site_profile(tmp_path: Path) -> None:
    profile, path = build_site_profile(
        project_root=tmp_path,
        workspace_root="data/sites",
        site_id="site_02",
        site_name="Second Site",
        role="seongsu_alley",
    )
    revision = profile["profile_revision"]
    updated = update_site_profile(
        path,
        gates={"roi": "passed"},
        status="roi_ready",
        spatial_grade="C",
    )
    assert updated["gates"]["roi"] == "passed"
    assert updated["status"] == "roi_ready"
    assert updated["spatial_plan"]["current_grade"] == "C"
    assert updated["profile_revision"] > revision
