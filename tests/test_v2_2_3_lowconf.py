from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.detector import Detection
from core.runtime_info import sha256_file, write_json
from core.v2_2_3_lowconf import (
    DEFAULT_THRESHOLDS,
    build_upload_bundle,
    normalize_thresholds,
    rank_configurations,
    run_low_confidence_prediction,
    validate_completed_dataset,
)
from core.v2_2_dataset import export_ground_truth


class FakeDetector:
    def __init__(self, model_path: Path, *, conf: float, imgsz: int, device: str) -> None:
        self._info = {
            "model_argument": str(model_path),
            "resolved_model_reference": str(model_path),
            "confidence_threshold": conf,
            "inference_image_size": imgsz,
            "resolved_device": device,
        }

    @property
    def model_info(self) -> dict:
        return dict(self._info)

    def warmup(self, frame: np.ndarray, *, iterations: int = 3) -> dict:
        return {"status": "success", "completed_iterations": iterations}

    def predict(self, frame: np.ndarray) -> list[Detection]:
        return [Detection(10, 5, 30, 45, 0.11)]


def _completed_24_frame_dataset(tmp_path: Path) -> Path:
    dataset = tmp_path / "한글경로" / "dataset"
    (dataset / "frames").mkdir(parents=True)
    (dataset / "annotations").mkdir(parents=True)
    (dataset / "predictions").mkdir(parents=True)

    manifest_frames = []
    ground_frames = []
    candidate_frames = []
    for index in range(24):
        frame_id = f"frame_{index:04d}"
        image_path = dataset / "frames" / f"{frame_id}.jpg"
        image = np.zeros((64, 96, 3), dtype=np.uint8)
        assert cv2.imencode(".jpg", image)[1].tofile(str(image_path)) is None
        record = {
            "frame_id": frame_id,
            "frame_index": index,
            "timestamp_sec": index / 30.0,
            "image_path": f"frames/{frame_id}.jpg",
            "width": 96,
            "height": 64,
            "sample_type": "regular_1s",
            "tags": ["test"],
            "reason": "",
            "notes": "",
        }
        manifest_frames.append(record)
        ground_frames.append(
            {
                **record,
                "review_status": "completed",
                "rejected_candidate_ids": [],
                "annotations": [
                    {
                        "annotation_id": f"ann_{index:04d}",
                        "label": "person",
                        "bbox_xyxy": [10, 5, 30, 45],
                        "source": "manual",
                        "candidate_id": None,
                        "model_sources": [],
                        "notes": "",
                    }
                ],
            }
        )
        candidate_frames.append(
            {
                "frame_id": frame_id,
                "frame_index": index,
                "candidate_count": 0,
                "review_candidate_count": 0,
                "out_of_scope_candidate_count": 0,
                "boundary_candidate_count": 0,
                "candidates": [],
            }
        )

    manifest = {
        "schema_version": "2.2.2",
        "dataset_id": "test24",
        "frames": manifest_frames,
        "evaluation_zone": None,
    }
    ground_truth = {
        "schema_version": "2.2.2",
        "dataset_id": "test24",
        "frames": ground_frames,
        "evaluation_zone": None,
    }
    candidates = {
        "schema_version": "2.2.2",
        "dataset_id": "test24",
        "frames": candidate_frames,
        "evaluation_zone": None,
    }
    write_json(dataset / "dataset_manifest.json", manifest)
    write_json(dataset / "candidates.json", candidates)
    write_json(dataset / "annotations" / "ground_truth.json", ground_truth)
    export_ground_truth(
        dataset_directory=dataset,
        ground_truth=ground_truth,
        candidates=candidates,
    )
    return dataset


def test_default_threshold_grid_and_base_guard() -> None:
    assert normalize_thresholds(DEFAULT_THRESHOLDS, base_confidence=0.10) == [
        0.1,
        0.12,
        0.15,
        0.18,
        0.2,
        0.22,
        0.25,
    ]
    with pytest.raises(ValueError, match="lower"):
        normalize_thresholds([0.09, 0.10], base_confidence=0.10)


def test_rank_configurations_applies_precision_floor_then_count_error() -> None:
    rows = [
        {
            "model_label": "C",
            "confidence_threshold": 0.10,
            "mae": 10.0,
            "wape_percent": 20.0,
            "precision": 0.89,
            "recall": 0.80,
            "f1": 0.84,
            "false_positive": 20,
        },
        {
            "model_label": "C",
            "confidence_threshold": 0.12,
            "mae": 12.0,
            "wape_percent": 24.0,
            "precision": 0.91,
            "recall": 0.75,
            "f1": 0.82,
            "false_positive": 10,
        },
        {
            "model_label": "D",
            "confidence_threshold": 0.12,
            "mae": 12.0,
            "wape_percent": 24.0,
            "precision": 0.93,
            "recall": 0.78,
            "f1": 0.84,
            "false_positive": 8,
        },
    ]
    result = rank_configurations(rows, precision_floor=0.90)
    selected = result["selected_configuration"]
    assert selected["model_label"] == "D"
    assert selected["confidence_threshold"] == 0.12
    assert result["eligible_configuration_count"] == 2
    assert result["lower_test_boundary_selected"] is False


def test_completed_dataset_validation_and_prediction_are_read_only(tmp_path: Path) -> None:
    dataset = _completed_24_frame_dataset(tmp_path)
    preflight = validate_completed_dataset(dataset)
    assert preflight["frame_count"] == 24
    assert preflight["completed_frames"] == 24
    assert preflight["person_annotation_count"] == 24

    ground_truth_path = dataset / "annotations" / "ground_truth.json"
    before = sha256_file(ground_truth_path)
    model = tmp_path / "fake.pt"
    model.write_bytes(b"fake-model")
    output = tmp_path / "experiment" / "predictions" / "C_base010_predictions.json"
    summary = run_low_confidence_prediction(
        dataset_directory=dataset,
        manifest=preflight["manifest"],
        model_label="C",
        model_path=model,
        output_path=output,
        base_confidence=0.10,
        imgsz=1280,
        device="cpu",
        warmup_iterations=1,
        detector_factory=FakeDetector,
    )
    assert output.is_file()
    document = json.loads(output.read_text(encoding="utf-8"))
    assert document["base_confidence"] == 0.10
    assert len(document["frames"]) == 24
    assert summary["detection_total"] == 24
    assert sha256_file(ground_truth_path) == before


def test_upload_bundle_excludes_nested_evaluation_bundle(tmp_path: Path) -> None:
    experiment = tmp_path / "exp"
    (experiment / "evaluation").mkdir(parents=True)
    (experiment / "a.txt").write_text("a", encoding="utf-8")
    (experiment / "evaluation" / "result.csv").write_text("x", encoding="utf-8")
    (experiment / "evaluation" / "evaluation_bundle.zip").write_bytes(b"nested")
    bundle = experiment / "v2_2_3_lowconf_evaluation_bundle.zip"
    build_upload_bundle(experiment_directory=experiment, bundle_path=bundle)
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
    assert "a.txt" in names
    assert "evaluation/result.csv" in names
    assert "evaluation/evaluation_bundle.zip" not in names
    assert "v2_2_3_lowconf_evaluation_bundle.zip" not in names
