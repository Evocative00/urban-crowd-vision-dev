from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from core.v2_2_dataset import (
    create_contact_sheet,
    create_manifest,
    extract_sample_frames,
    merge_prediction_union,
    prediction_document,
    validate_sample_plan,
)


def _write_video(path: Path, frames: int = 12, fps: float = 6.0) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 90)
    )
    assert writer.isOpened()
    for index in range(frames):
        image = np.full((90, 160, 3), index * 10, dtype=np.uint8)
        cv2.putText(image, str(index), (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        writer.write(image)
    writer.release()


def test_approved_sample_plan_has_24_unique_frames() -> None:
    project_root = Path(__file__).resolve().parents[1]
    plan = json.loads(
        (project_root / "config" / "v2_2_crossing_sample_plan.json").read_text(
            encoding="utf-8"
        )
    )
    samples = validate_sample_plan(plan, total_frames=594)
    assert len(samples) == 24
    assert len({sample["frame_index"] for sample in samples}) == 24
    assert [sample["frame_index"] for sample in samples[:3]] == [0, 30, 46]
    assert [sample["frame_index"] for sample in samples[-3:]] == [540, 560, 570]


def test_extract_frames_sequentially_and_make_contact_sheet(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    _write_video(video)
    plan = {
        "samples": [
            {"frame_index": 0, "sample_type": "regular", "tags": []},
            {"frame_index": 5, "sample_type": "event", "tags": ["event"]},
            {"frame_index": 11, "sample_type": "regular", "tags": []},
        ]
    }
    dataset = tmp_path / "dataset"
    video_info, frames = extract_sample_frames(
        video_path=video,
        dataset_directory=dataset,
        plan=plan,
    )
    assert video_info["frame_count"] == 12
    assert [frame["frame_index"] for frame in frames] == [0, 5, 11]
    assert all((dataset / frame["image_path"]).is_file() for frame in frames)
    contact = create_contact_sheet(
        dataset_directory=dataset,
        frames=frames,
        output_path=dataset / "contact.jpg",
        columns=2,
        thumb_width=160,
        thumb_height=90,
    )
    assert contact.is_file()
    manifest = create_manifest(
        dataset_id="synthetic",
        dataset_directory=dataset,
        video_info=video_info,
        plan=plan,
        frames=frames,
    )
    assert manifest["dataset_id"] == "synthetic"
    assert len(manifest["frames"]) == 3


def test_merge_prediction_union_deduplicates_cross_model_boxes() -> None:
    frames = [
        {
            "frame_id": "frame_0000",
            "frame_index": 0,
            "width": 200,
            "height": 100,
        }
    ]
    doc_c = prediction_document(
        dataset_id="d",
        model_label="C",
        model_info={"model_argument": "n.pt"},
        frames=frames,
        detections_by_frame={
            "frame_0000": [
                {"bbox_xyxy": [10, 10, 50, 90], "confidence": 0.8},
                {"bbox_xyxy": [120, 20, 150, 90], "confidence": 0.6},
            ]
        },
        base_confidence=0.2,
        imgsz=1280,
    )
    doc_d = prediction_document(
        dataset_id="d",
        model_label="D",
        model_info={"model_argument": "s.pt"},
        frames=frames,
        detections_by_frame={
            "frame_0000": [
                {"bbox_xyxy": [12, 12, 51, 91], "confidence": 0.9},
                {"bbox_xyxy": [170, 20, 195, 90], "confidence": 0.7},
            ]
        },
        base_confidence=0.2,
        imgsz=1280,
    )
    union = merge_prediction_union(
        dataset_id="d",
        frames=frames,
        prediction_documents=[doc_c, doc_d],
        merge_iou_threshold=0.5,
    )
    candidates = union["frames"][0]["candidates"]
    assert len(candidates) == 3
    shared = [candidate for candidate in candidates if candidate["model_labels"] == ["C", "D"]]
    assert len(shared) == 1
    assert shared[0]["representative_confidence"] == 0.9
    assert len(shared[0]["sources"]) == 2


def test_preparation_bundle_contains_review_artifacts(tmp_path: Path) -> None:
    from prepare_v2_2_dataset import _write_preparation_artifacts
    import zipfile

    dataset = tmp_path / "dataset"
    (dataset / "frames").mkdir(parents=True)
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    assert cv2.imwrite(str(dataset / "frames" / "frame_0000.jpg"), image)
    manifest = {
        "dataset_id": "bundle-test",
        "frames": [
            {
                "frame_id": "frame_0000",
                "frame_index": 0,
                "timestamp_sec": 0.0,
                "image_path": "frames/frame_0000.jpg",
                "sample_type": "event",
                "tags": ["test"],
            }
        ],
    }
    (dataset / "dataset_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert cv2.imwrite(str(dataset / "sample_contact_sheet.jpg"), image)
    docs = []
    for label in ("C", "D"):
        doc = prediction_document(
            dataset_id="bundle-test",
            model_label=label,
            model_info={"model_argument": f"{label}.pt"},
            frames=[{"frame_id": "frame_0000", "frame_index": 0, "width": 200, "height": 100}],
            detections_by_frame={
                "frame_0000": [
                    {"bbox_xyxy": [10, 10, 50, 90], "confidence": 0.8}
                ]
            },
            base_confidence=0.2,
            imgsz=1280,
        )
        docs.append(doc)
        prediction_path = dataset / "predictions" / f"{label}_predictions.json"
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_path.write_text(json.dumps(doc), encoding="utf-8")
    union = merge_prediction_union(
        dataset_id="bundle-test",
        frames=[{"frame_id": "frame_0000", "frame_index": 0, "width": 200, "height": 100}],
        prediction_documents=docs,
        merge_iou_threshold=0.5,
    )
    (dataset / "candidates.json").write_text(json.dumps(union), encoding="utf-8")
    artifacts = _write_preparation_artifacts(
        dataset_directory=dataset,
        manifest=manifest,
        prediction_documents=docs,
        candidates=union,
    )
    bundle = Path(artifacts["preparation_bundle_zip"])
    assert bundle.is_file()
    with zipfile.ZipFile(bundle) as archive:
        names = archive.namelist()
        assert "candidate_summary.csv" in names
        assert "preparation_summary.json" in names
        assert "candidate_previews/frame_0000.jpg" in names
