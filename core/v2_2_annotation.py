"""Mutable annotation-session logic used by the OpenCV V2.2 reviewer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from .evaluation_zone import box_in_evaluation_zone, normalize_evaluation_zone
from .runtime_info import utc_now_iso, write_json
from .v2_2_dataset import (
    CANDIDATES_FILENAME,
    GROUND_TRUTH_FILENAME,
    MANIFEST_FILENAME,
    VALID_LABELS,
    candidate_frame_map,
    candidate_resolution,
    new_annotation_id,
    normalize_xyxy,
    read_json,
    save_ground_truth,
)


class AnnotationSession:
    """Load, edit, validate, and atomically save one V2.2 annotation dataset."""

    def __init__(self, dataset_directory: str | Path) -> None:
        self.dataset_directory = Path(dataset_directory).expanduser().resolve()
        self.manifest = read_json(self.dataset_directory / MANIFEST_FILENAME)
        candidate_path = self.dataset_directory / CANDIDATES_FILENAME
        self.candidates = (
            read_json(candidate_path)
            if candidate_path.is_file()
            else {
                "schema_version": "2.2.0",
                "dataset_id": self.manifest.get("dataset_id"),
                "frames": [],
            }
        )
        self.ground_truth = read_json(
            self.dataset_directory / "annotations" / GROUND_TRUTH_FILENAME
        )
        self.evaluation_zone = normalize_evaluation_zone(
            self.ground_truth.get("evaluation_zone")
            or self.manifest.get("evaluation_zone")
            or self.candidates.get("evaluation_zone")
        )
        self.ground_truth["evaluation_zone"] = self.evaluation_zone
        self._candidate_map = candidate_frame_map(self.candidates)
        self._frame_map = {
            str(frame["frame_id"]): frame
            for frame in self.ground_truth.get("frames", [])
        }
        self.frame_ids = [
            str(frame["frame_id"]) for frame in self.ground_truth.get("frames", [])
        ]
        if not self.frame_ids:
            raise ValueError("The ground-truth document has no frames.")
        manifest_frame_ids = {
            str(frame["frame_id"]) for frame in self.manifest.get("frames", [])
        }
        if set(self.frame_ids) != manifest_frame_ids:
            raise ValueError("Manifest and ground-truth frame sets do not match.")
        self.dirty = False

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.ground_truth)

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        self.ground_truth = deepcopy(dict(snapshot))
        self._frame_map = {
            str(frame["frame_id"]): frame
            for frame in self.ground_truth.get("frames", [])
        }
        self.dirty = True

    def frame(self, frame_id: str) -> dict[str, Any]:
        try:
            return self._frame_map[frame_id]
        except KeyError as exc:
            raise KeyError(f"Unknown frame_id: {frame_id}") from exc

    def candidate_frame(self, frame_id: str) -> dict[str, Any]:
        return self._candidate_map.get(
            frame_id,
            {"frame_id": frame_id, "candidate_count": 0, "candidates": []},
        )

    def candidates_for_frame(self, frame_id: str) -> list[dict[str, Any]]:
        return [
            dict(candidate)
            for candidate in self.candidate_frame(frame_id).get("candidates", [])
        ]

    def review_candidates_for_frame(self, frame_id: str) -> list[dict[str, Any]]:
        return [
            candidate
            for candidate in self.candidates_for_frame(frame_id)
            if bool(candidate.get("requires_review", True))
        ]

    def out_of_scope_candidates_for_frame(self, frame_id: str) -> list[dict[str, Any]]:
        return [
            candidate
            for candidate in self.candidates_for_frame(frame_id)
            if not bool(candidate.get("requires_review", True))
        ]

    def candidate_by_id(self, frame_id: str, candidate_id: str) -> dict[str, Any]:
        for candidate in self.candidates_for_frame(frame_id):
            if str(candidate.get("candidate_id")) == candidate_id:
                return candidate
        raise KeyError(f"Unknown candidate in {frame_id}: {candidate_id}")

    def annotation_by_id(self, frame_id: str, annotation_id: str) -> dict[str, Any]:
        for annotation in self.frame(frame_id).get("annotations", []):
            if str(annotation.get("annotation_id")) == annotation_id:
                return annotation
        raise KeyError(f"Unknown annotation in {frame_id}: {annotation_id}")

    def pending_candidates(self, frame_id: str) -> list[dict[str, Any]]:
        resolution = candidate_resolution(
            self.frame(frame_id), self.candidate_frame(frame_id)
        )
        pending_ids = set(resolution["pending_candidate_ids"])
        return [
            candidate
            for candidate in self.candidates_for_frame(frame_id)
            if str(candidate.get("candidate_id")) in pending_ids
        ]

    def resolution(self, frame_id: str) -> dict[str, Any]:
        return candidate_resolution(
            self.frame(frame_id), self.candidate_frame(frame_id)
        )

    def label_counts(self, frame_id: str) -> dict[str, int]:
        annotations = self.frame(frame_id).get("annotations", [])
        return {
            label: sum(str(annotation.get("label")) == label for annotation in annotations)
            for label in VALID_LABELS
        }

    def _ensure_box_in_scope(
        self,
        *,
        bbox_xyxy: list[float | int],
        action: str,
    ) -> None:
        if not box_in_evaluation_zone(bbox_xyxy, self.evaluation_zone):
            raise ValueError(
                f"{action} is outside the quantitative evaluation zone. "
                "The Mixkit upper area is qualitative-only."
            )

    def _ensure_candidate_reviewable(
        self,
        *,
        frame_id: str,
        candidate_id: str,
    ) -> dict[str, Any]:
        candidate = self.candidate_by_id(frame_id, candidate_id)
        if not bool(candidate.get("requires_review", True)):
            raise ValueError(
                "This candidate is outside the quantitative evaluation zone and "
                "does not require a manual decision."
            )
        return candidate

    def _touch(self, frame_id: str) -> None:
        frame = self.frame(frame_id)
        frame["updated_at_utc"] = utc_now_iso()
        if frame.get("review_status") != "completed":
            frame["review_status"] = "in_progress"
        self.ground_truth["updated_at_utc"] = utc_now_iso()
        self.dirty = True

    def label_candidate(
        self,
        *,
        frame_id: str,
        candidate_id: str,
        label: str,
    ) -> str:
        if label not in VALID_LABELS:
            raise ValueError(f"Unsupported label: {label}")
        frame = self.frame(frame_id)
        candidate = self._ensure_candidate_reviewable(
            frame_id=frame_id,
            candidate_id=candidate_id,
        )
        for annotation in frame.get("annotations", []):
            if str(annotation.get("candidate_id", "")) == candidate_id:
                annotation["label"] = label
                annotation["updated_at_utc"] = utc_now_iso()
                self._touch(frame_id)
                return str(annotation["annotation_id"])

        frame["rejected_candidate_ids"] = [
            value
            for value in frame.get("rejected_candidate_ids", [])
            if str(value) != candidate_id
        ]
        confidence_by_model: dict[str, float] = {}
        for source in candidate.get("sources", []):
            model_label = str(source.get("model_label", "model"))
            confidence_by_model[model_label] = max(
                float(source.get("confidence", 0.0)),
                confidence_by_model.get(model_label, 0.0),
            )
        candidate_box = normalize_xyxy(candidate["bbox_xyxy"])
        if not box_in_evaluation_zone(candidate_box, self.evaluation_zone):
            in_scope_sources = [
                source
                for source in candidate.get("sources", [])
                if box_in_evaluation_zone(source["bbox_xyxy"], self.evaluation_zone)
            ]
            if not in_scope_sources:
                raise ValueError(
                    "Candidate has no in-zone source box and cannot become ground truth."
                )
            candidate_box = normalize_xyxy(
                max(
                    in_scope_sources,
                    key=lambda source: float(source.get("confidence", 0.0)),
                )["bbox_xyxy"]
            )
        annotation_id = new_annotation_id(frame_id)
        frame.setdefault("annotations", []).append(
            {
                "annotation_id": annotation_id,
                "label": label,
                "bbox_xyxy": candidate_box,
                "source": "candidate_union",
                "candidate_id": candidate_id,
                "model_sources": list(candidate.get("model_labels", [])),
                "confidence_by_model": confidence_by_model,
                "notes": "",
                "created_at_utc": utc_now_iso(),
                "updated_at_utc": utc_now_iso(),
            }
        )
        self._touch(frame_id)
        return annotation_id

    def add_manual_annotation(
        self,
        *,
        frame_id: str,
        bbox_xyxy: list[float | int],
        label: str = "person",
    ) -> str:
        if label not in VALID_LABELS:
            raise ValueError(f"Unsupported label: {label}")
        normalized_box = normalize_xyxy(bbox_xyxy)
        self._ensure_box_in_scope(
            bbox_xyxy=normalized_box,
            action=f"Manual {label} annotation",
        )
        frame = self.frame(frame_id)
        annotation_id = new_annotation_id(frame_id)
        frame.setdefault("annotations", []).append(
            {
                "annotation_id": annotation_id,
                "label": label,
                "bbox_xyxy": normalized_box,
                "source": "manual",
                "candidate_id": None,
                "model_sources": [],
                "confidence_by_model": {},
                "notes": "",
                "created_at_utc": utc_now_iso(),
                "updated_at_utc": utc_now_iso(),
            }
        )
        self._touch(frame_id)
        return annotation_id

    def set_annotation_label(
        self,
        *,
        frame_id: str,
        annotation_id: str,
        label: str,
    ) -> None:
        if label not in VALID_LABELS:
            raise ValueError(f"Unsupported label: {label}")
        annotation = self.annotation_by_id(frame_id, annotation_id)
        annotation["label"] = label
        annotation["updated_at_utc"] = utc_now_iso()
        self._touch(frame_id)

    def set_annotation_box(
        self,
        *,
        frame_id: str,
        annotation_id: str,
        bbox_xyxy: list[float | int],
    ) -> None:
        annotation = self.annotation_by_id(frame_id, annotation_id)
        normalized_box = normalize_xyxy(bbox_xyxy)
        self._ensure_box_in_scope(
            bbox_xyxy=normalized_box,
            action="Edited annotation",
        )
        annotation["bbox_xyxy"] = normalized_box
        annotation["updated_at_utc"] = utc_now_iso()
        self._touch(frame_id)

    def reject_candidate(self, *, frame_id: str, candidate_id: str) -> None:
        self._ensure_candidate_reviewable(
            frame_id=frame_id,
            candidate_id=candidate_id,
        )
        frame = self.frame(frame_id)
        frame["annotations"] = [
            annotation
            for annotation in frame.get("annotations", [])
            if str(annotation.get("candidate_id", "")) != candidate_id
        ]
        rejected = {str(value) for value in frame.get("rejected_candidate_ids", [])}
        rejected.add(candidate_id)
        frame["rejected_candidate_ids"] = sorted(rejected)
        self._touch(frame_id)

    def delete_annotation(self, *, frame_id: str, annotation_id: str) -> None:
        frame = self.frame(frame_id)
        annotation = self.annotation_by_id(frame_id, annotation_id)
        candidate_id = annotation.get("candidate_id")
        frame["annotations"] = [
            value
            for value in frame.get("annotations", [])
            if str(value.get("annotation_id")) != annotation_id
        ]
        if candidate_id:
            rejected = {str(value) for value in frame.get("rejected_candidate_ids", [])}
            rejected.add(str(candidate_id))
            frame["rejected_candidate_ids"] = sorted(rejected)
        self._touch(frame_id)

    def reopen_candidate(self, *, frame_id: str, candidate_id: str) -> None:
        self._ensure_candidate_reviewable(
            frame_id=frame_id,
            candidate_id=candidate_id,
        )
        frame = self.frame(frame_id)
        frame["rejected_candidate_ids"] = [
            value
            for value in frame.get("rejected_candidate_ids", [])
            if str(value) != candidate_id
        ]
        frame["annotations"] = [
            annotation
            for annotation in frame.get("annotations", [])
            if str(annotation.get("candidate_id", "")) != candidate_id
        ]
        self._touch(frame_id)

    def mark_completed(self, frame_id: str) -> None:
        resolution = self.resolution(frame_id)
        if resolution["pending_candidate_count"]:
            raise ValueError(
                f"Resolve or reject all candidates first: "
                f"{resolution['pending_candidate_count']} pending."
            )
        frame = self.frame(frame_id)
        frame["review_status"] = "completed"
        frame["updated_at_utc"] = utc_now_iso()
        self.ground_truth["updated_at_utc"] = utc_now_iso()
        self.dirty = True

    def mark_in_progress(self, frame_id: str) -> None:
        frame = self.frame(frame_id)
        frame["review_status"] = "in_progress"
        frame["updated_at_utc"] = utc_now_iso()
        self.ground_truth["updated_at_utc"] = utc_now_iso()
        self.dirty = True

    def save_json_only(self) -> str:
        self.ground_truth["updated_at_utc"] = utc_now_iso()
        path = self.dataset_directory / "annotations" / GROUND_TRUTH_FILENAME
        write_json(path, self.ground_truth)
        self.dirty = False
        return str(path)

    def save(self) -> dict[str, str]:
        exports = save_ground_truth(
            dataset_directory=self.dataset_directory,
            ground_truth=self.ground_truth,
            candidates=self.candidates,
        )
        self.dirty = False
        return exports

    def completion_summary(self) -> dict[str, Any]:
        statuses = {status: 0 for status in ("not_started", "in_progress", "completed")}
        pending = 0
        review_candidates = 0
        out_of_scope_candidates = 0
        boundary_candidates = 0
        label_totals = {label: 0 for label in VALID_LABELS}
        for frame_id in self.frame_ids:
            frame = self.frame(frame_id)
            status = str(frame.get("review_status", "not_started"))
            statuses[status] = statuses.get(status, 0) + 1
            resolution = self.resolution(frame_id)
            pending += int(resolution["pending_candidate_count"])
            review_candidates += int(resolution["review_candidate_count"])
            out_of_scope_candidates += int(
                resolution["out_of_scope_candidate_count"]
            )
            boundary_candidates += int(resolution["boundary_candidate_count"])
            for label, value in self.label_counts(frame_id).items():
                label_totals[label] += value
        return {
            "frame_count": len(self.frame_ids),
            "review_status_counts": statuses,
            "pending_candidate_count": pending,
            "review_candidate_count": review_candidates,
            "out_of_scope_candidate_count": out_of_scope_candidates,
            "boundary_candidate_count": boundary_candidates,
            "evaluation_zone": self.evaluation_zone,
            "label_counts": label_totals,
        }
