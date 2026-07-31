from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from core.runtime_info import write_json
from core.v2_2_annotation import AnnotationSession
from core.v2_2_dataset import create_initial_ground_truth


def _dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset"
    (dataset / "frames").mkdir(parents=True)
    (dataset / "annotations").mkdir(parents=True)
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert cv2.imwrite(str(dataset / "frames" / "frame_0000.jpg"), image)
    manifest = {
        "schema_version": "2.2.0",
        "dataset_id": "test",
        "frames": [
            {
                "frame_id": "frame_0000",
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "image_path": "frames/frame_0000.jpg",
                "sample_type": "event",
                "tags": ["hard_negative"],
                "reason": "test",
                "notes": "",
            }
        ],
    }
    candidates = {
        "schema_version": "2.2.0",
        "dataset_id": "test",
        "frames": [
            {
                "frame_id": "frame_0000",
                "frame_index": 0,
                "candidate_count": 2,
                "candidates": [
                    {
                        "candidate_id": "c1",
                        "bbox_xyxy": [10, 10, 50, 90],
                        "representative_confidence": 0.8,
                        "model_labels": ["C", "D"],
                        "sources": [
                            {"model_label": "C", "confidence": 0.8, "bbox_xyxy": [10, 10, 50, 90]}
                        ],
                    },
                    {
                        "candidate_id": "c2",
                        "bbox_xyxy": [100, 10, 140, 90],
                        "representative_confidence": 0.5,
                        "model_labels": ["D"],
                        "sources": [
                            {"model_label": "D", "confidence": 0.5, "bbox_xyxy": [100, 10, 140, 90]}
                        ],
                    },
                ],
            }
        ],
    }
    ground_truth = create_initial_ground_truth(dataset_id="test", manifest=manifest)
    write_json(dataset / "dataset_manifest.json", manifest)
    write_json(dataset / "candidates.json", candidates)
    write_json(dataset / "annotations" / "ground_truth.json", ground_truth)
    return dataset


def test_annotation_session_resolves_candidates_and_exports(tmp_path: Path) -> None:
    session = AnnotationSession(_dataset(tmp_path))
    assert session.resolution("frame_0000")["pending_candidate_count"] == 2
    annotation_id = session.label_candidate(
        frame_id="frame_0000", candidate_id="c1", label="person"
    )
    assert session.annotation_by_id("frame_0000", annotation_id)["label"] == "person"
    session.reject_candidate(frame_id="frame_0000", candidate_id="c2")
    manual_id = session.add_manual_annotation(
        frame_id="frame_0000", bbox_xyxy=[150, 20, 180, 95], label="person"
    )
    assert session.annotation_by_id("frame_0000", manual_id)["source"] == "manual"
    assert session.resolution("frame_0000")["pending_candidate_count"] == 0
    session.mark_completed("frame_0000")
    exports = session.save()
    assert Path(exports["counts_csv"]).is_file()
    assert Path(exports["boxes_csv"]).is_file()
    assert Path(exports["coco_json"]).is_file()
    assert session.completion_summary()["label_counts"]["person"] == 2


def test_completed_frame_requires_all_candidates_resolved(tmp_path: Path) -> None:
    session = AnnotationSession(_dataset(tmp_path))
    with pytest.raises(ValueError, match="pending"):
        session.mark_completed("frame_0000")


def test_snapshot_restore_supports_undo(tmp_path: Path) -> None:
    session = AnnotationSession(_dataset(tmp_path))
    snapshot = session.snapshot()
    session.reject_candidate(frame_id="frame_0000", candidate_id="c1")
    assert session.resolution("frame_0000")["pending_candidate_count"] == 1
    session.restore(snapshot)
    assert session.resolution("frame_0000")["pending_candidate_count"] == 2
