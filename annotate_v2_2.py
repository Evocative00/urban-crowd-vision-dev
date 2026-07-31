"""OpenCV-based manual reviewer for the V2.2 24-frame ground-truth set.

The tool is intentionally desktop/local. It never uploads images and does not use
face recognition. Candidate boxes from models C and D are review aids only.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.evaluation_zone import evaluation_zone_label, horizontal_boundary_y
from core.unicode_image_io import read_image
from core.v2_2_annotation import AnnotationSession
from core.v2_2_dataset import box_area, normalize_xyxy, point_in_box


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "v2_2_eval" / "crossing_v2_2_24f"
WINDOW_NAME = "V2.2 Ground Truth Reviewer"
HEADER_HEIGHT = 116


LABEL_COLORS = {
    "person": (0, 210, 0),
    "hard_negative": (0, 0, 255),
    "ignore": (255, 255, 0),
    "pending": (0, 215, 255),
    "out_of_scope": (135, 135, 135),
    "evaluation_boundary": (0, 140, 255),
}


@dataclass
class Viewport:
    image_width: int
    image_height: int
    display_width: int
    display_height: int
    zoom: float = 1.0
    center_x: float | None = None
    center_y: float | None = None

    def __post_init__(self) -> None:
        if self.center_x is None:
            self.center_x = self.image_width / 2.0
        if self.center_y is None:
            self.center_y = self.image_height / 2.0
        self._clamp_center()

    @property
    def crop(self) -> tuple[float, float, float, float]:
        view_width = self.image_width / self.zoom
        view_height = self.image_height / self.zoom
        x1 = float(self.center_x) - view_width / 2.0
        y1 = float(self.center_y) - view_height / 2.0
        return (x1, y1, x1 + view_width, y1 + view_height)

    def _clamp_center(self) -> None:
        view_width = self.image_width / self.zoom
        view_height = self.image_height / self.zoom
        half_width = view_width / 2.0
        half_height = view_height / 2.0
        if view_width >= self.image_width:
            self.center_x = self.image_width / 2.0
        else:
            self.center_x = min(max(float(self.center_x), half_width), self.image_width - half_width)
        if view_height >= self.image_height:
            self.center_y = self.image_height / 2.0
        else:
            self.center_y = min(max(float(self.center_y), half_height), self.image_height - half_height)

    def source_to_display(self, point: tuple[float, float]) -> tuple[int, int]:
        x1, y1, x2, y2 = self.crop
        x = (point[0] - x1) / (x2 - x1) * self.display_width
        y = (point[1] - y1) / (y2 - y1) * self.display_height
        return (int(round(x)), int(round(y)))

    def display_to_source(self, point: tuple[int, int]) -> tuple[float, float]:
        x1, y1, x2, y2 = self.crop
        x = x1 + point[0] / max(1, self.display_width) * (x2 - x1)
        y = y1 + point[1] / max(1, self.display_height) * (y2 - y1)
        return (
            min(max(x, 0.0), self.image_width - 1.0),
            min(max(y, 0.0), self.image_height - 1.0),
        )

    def set_zoom_at(self, new_zoom: float, display_point: tuple[int, int]) -> None:
        new_zoom = min(max(float(new_zoom), 1.0), 8.0)
        if math.isclose(new_zoom, self.zoom, rel_tol=1e-9):
            return
        source_point = self.display_to_source(display_point)
        fraction_x = display_point[0] / max(1, self.display_width)
        fraction_y = display_point[1] / max(1, self.display_height)
        new_view_width = self.image_width / new_zoom
        new_view_height = self.image_height / new_zoom
        new_x1 = source_point[0] - fraction_x * new_view_width
        new_y1 = source_point[1] - fraction_y * new_view_height
        self.zoom = new_zoom
        self.center_x = new_x1 + new_view_width / 2.0
        self.center_y = new_y1 + new_view_height / 2.0
        self._clamp_center()

    def pan_source(self, delta_x: float, delta_y: float) -> None:
        self.center_x = float(self.center_x) + delta_x
        self.center_y = float(self.center_y) + delta_y
        self._clamp_center()

    def fit(self) -> None:
        self.zoom = 1.0
        self.center_x = self.image_width / 2.0
        self.center_y = self.image_height / 2.0
        self._clamp_center()

    def render_image(self, image: np.ndarray) -> np.ndarray:
        x1, y1, x2, y2 = self.crop
        ix1 = max(0, int(math.floor(x1)))
        iy1 = max(0, int(math.floor(y1)))
        ix2 = min(self.image_width, int(math.ceil(x2)))
        iy2 = min(self.image_height, int(math.ceil(y2)))
        crop = image[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            crop = image
        return cv2.resize(
            crop,
            (self.display_width, self.display_height),
            interpolation=cv2.INTER_LINEAR if self.zoom > 1.0 else cv2.INTER_AREA,
        )


class AnnotationApp:
    def __init__(
        self,
        *,
        dataset_directory: Path,
        max_display_width: int,
        max_display_height: int,
        start_frame_index: int | None,
    ) -> None:
        self.session = AnnotationSession(dataset_directory)
        self.max_display_width = int(max_display_width)
        self.max_display_height = int(max_display_height)
        self.current_position = self._initial_position(start_frame_index)
        self.image: np.ndarray | None = None
        self.viewport: Viewport | None = None
        self.selected: tuple[str, str] | None = None
        self.add_mode: str | None = None
        self.drag_start: tuple[float, float] | None = None
        self.drag_current: tuple[float, float] | None = None
        self.pan_anchor_display: tuple[int, int] | None = None
        self.pan_anchor_center: tuple[float, float] | None = None
        self.cursor_display = (0, 0)
        self.message = (
            "Ready. Resolve yellow in-zone candidates only; gray upper-zone boxes are qualitative."
        )
        self.show_out_of_scope = True
        self.undo_stack: list[dict[str, Any]] = []
        self._load_current_image(reset_view=True)

    def _initial_position(self, start_frame_index: int | None) -> int:
        if start_frame_index is not None:
            distances = [
                abs(int(self.session.frame(frame_id)["frame_index"]) - start_frame_index)
                for frame_id in self.session.frame_ids
            ]
            return int(np.argmin(distances))
        for position, frame_id in enumerate(self.session.frame_ids):
            if self.session.frame(frame_id).get("review_status") != "completed":
                return position
        return 0

    @property
    def frame_id(self) -> str:
        return self.session.frame_ids[self.current_position]

    @property
    def frame_record(self) -> dict[str, Any]:
        return self.session.frame(self.frame_id)

    def _display_dimensions(self, width: int, height: int) -> tuple[int, int]:
        scale = min(
            self.max_display_width / width,
            self.max_display_height / height,
            1.0,
        )
        return (max(320, int(round(width * scale))), max(180, int(round(height * scale))))

    def _load_current_image(self, *, reset_view: bool) -> None:
        image_path = self.session.dataset_directory / str(self.frame_record["image_path"])
        image = read_image(image_path)
        if image is None:
            raise RuntimeError(f"Could not read frame image: {image_path}")
        self.image = image
        height, width = image.shape[:2]
        display_width, display_height = self._display_dimensions(width, height)
        if reset_view or self.viewport is None:
            self.viewport = Viewport(
                image_width=width,
                image_height=height,
                display_width=display_width,
                display_height=display_height,
            )
        else:
            self.viewport = Viewport(
                image_width=width,
                image_height=height,
                display_width=display_width,
                display_height=display_height,
                zoom=self.viewport.zoom,
                center_x=width / 2.0,
                center_y=height / 2.0,
            )
        self.selected = None
        self.add_mode = None
        self.drag_start = None
        self.drag_current = None

    def _push_undo(self) -> None:
        self.undo_stack.append(self.session.snapshot())
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)

    def _autosave_json(self) -> None:
        self.session.save_json_only()

    def _candidate_map(self) -> dict[str, dict[str, Any]]:
        return {
            str(candidate["candidate_id"]): candidate
            for candidate in self.session.candidates_for_frame(self.frame_id)
        }

    def _annotation_map(self) -> dict[str, dict[str, Any]]:
        return {
            str(annotation["annotation_id"]): annotation
            for annotation in self.frame_record.get("annotations", [])
        }

    def _hit_test(self, source_point: tuple[float, float]) -> tuple[str, str] | None:
        hits: list[tuple[float, str, str]] = []
        for annotation in self.frame_record.get("annotations", []):
            box = annotation.get("bbox_xyxy", [])
            if point_in_box(source_point, box):
                hits.append((box_area(box), "annotation", str(annotation["annotation_id"])))
        for candidate in self.session.pending_candidates(self.frame_id):
            box = candidate.get("bbox_xyxy", [])
            if point_in_box(source_point, box):
                hits.append((box_area(box), "candidate", str(candidate["candidate_id"])))
        if not hits:
            return None
        hits.sort(key=lambda item: item[0])
        _, kind, identifier = hits[0]
        return (kind, identifier)

    def _selected_box(self) -> list[float] | None:
        if self.selected is None:
            return None
        kind, identifier = self.selected
        try:
            if kind == "annotation":
                return normalize_xyxy(
                    self.session.annotation_by_id(self.frame_id, identifier)["bbox_xyxy"]
                )
            return normalize_xyxy(
                self.session.candidate_by_id(self.frame_id, identifier)["bbox_xyxy"]
            )
        except KeyError:
            self.selected = None
            return None

    def _label_selected(self, label: str) -> None:
        if self.selected is None:
            self.message = "Select a yellow or labeled box first."
            return
        snapshot = self.session.snapshot()
        kind, identifier = self.selected
        try:
            if kind == "candidate":
                annotation_id = self.session.label_candidate(
                    frame_id=self.frame_id,
                    candidate_id=identifier,
                    label=label,
                )
                self.selected = ("annotation", annotation_id)
            else:
                self.session.set_annotation_label(
                    frame_id=self.frame_id,
                    annotation_id=identifier,
                    label=label,
                )
        except ValueError as exc:
            self.session.restore(snapshot)
            self.session.dirty = False
            self.message = str(exc)
            return
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)
        self._autosave_json()
        self.message = f"Labeled selected box as {label}."

    def _reject_or_delete_selected(self) -> None:
        if self.selected is None:
            self.message = "Select a box first."
            return
        snapshot = self.session.snapshot()
        kind, identifier = self.selected
        try:
            if kind == "candidate":
                self.session.reject_candidate(
                    frame_id=self.frame_id,
                    candidate_id=identifier,
                )
                self.message = "Rejected candidate. It will not count as ground truth."
            else:
                self.session.delete_annotation(
                    frame_id=self.frame_id,
                    annotation_id=identifier,
                )
                self.message = "Deleted annotation; linked candidate was rejected."
        except ValueError as exc:
            self.session.restore(snapshot)
            self.session.dirty = False
            self.message = str(exc)
            return
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)
        self.selected = None
        self._autosave_json()

    def _add_manual_box(self, box: list[float], label: str) -> None:
        if box_area(box) < 16.0:
            self.message = "Box too small; no annotation added."
            return
        snapshot = self.session.snapshot()
        try:
            annotation_id = self.session.add_manual_annotation(
                frame_id=self.frame_id,
                bbox_xyxy=box,
                label=label,
            )
        except ValueError as exc:
            self.session.restore(snapshot)
            self.session.dirty = False
            self.message = str(exc)
            return
        self.undo_stack.append(snapshot)
        if len(self.undo_stack) > 40:
            self.undo_stack.pop(0)
        self.selected = ("annotation", annotation_id)
        self._autosave_json()
        self.message = f"Added manual {label} box."

    def _change_frame(self, delta: int) -> None:
        self.session.save()
        self.current_position = (self.current_position + delta) % len(self.session.frame_ids)
        self._load_current_image(reset_view=True)
        self.message = "Frame changed."

    def _next_incomplete(self) -> None:
        for offset in range(1, len(self.session.frame_ids) + 1):
            position = (self.current_position + offset) % len(self.session.frame_ids)
            frame_id = self.session.frame_ids[position]
            if self.session.frame(frame_id).get("review_status") != "completed":
                self.session.save()
                self.current_position = position
                self._load_current_image(reset_view=True)
                self.message = "Moved to next incomplete frame."
                return
        self.message = "All frames are marked completed."

    def _complete_current(self) -> None:
        try:
            self._push_undo()
            self.session.mark_completed(self.frame_id)
            self.session.save()
            self.message = "Frame completed and exported."
        except ValueError as exc:
            if self.undo_stack:
                self.undo_stack.pop()
            self.message = str(exc)

    def _reopen_current(self) -> None:
        self._push_undo()
        self.session.mark_in_progress(self.frame_id)
        self._autosave_json()
        self.message = "Frame reopened for editing."

    def _undo(self) -> None:
        if not self.undo_stack:
            self.message = "Nothing to undo."
            return
        snapshot = self.undo_stack.pop()
        self.session.restore(snapshot)
        self._autosave_json()
        self.selected = None
        self.message = "Undid the last annotation action."

    def _draw_box(
        self,
        canvas: np.ndarray,
        box: list[float] | tuple[float, ...],
        color: tuple[int, int, int],
        text: str,
        *,
        selected: bool,
        dashed: bool = False,
    ) -> None:
        assert self.viewport is not None
        x1, y1, x2, y2 = normalize_xyxy(box)
        dx1, dy1 = self.viewport.source_to_display((x1, y1))
        dx2, dy2 = self.viewport.source_to_display((x2, y2))
        if dx2 < 0 or dy2 < 0 or dx1 >= canvas.shape[1] or dy1 >= canvas.shape[0]:
            return
        dx1 = min(max(dx1, 0), canvas.shape[1] - 1)
        dy1 = min(max(dy1, 0), canvas.shape[0] - 1)
        dx2 = min(max(dx2, 0), canvas.shape[1] - 1)
        dy2 = min(max(dy2, 0), canvas.shape[0] - 1)
        thickness = 4 if selected else 2
        if dashed:
            segment = 12
            for x in range(dx1, dx2, segment * 2):
                cv2.line(canvas, (x, dy1), (min(x + segment, dx2), dy1), color, thickness)
                cv2.line(canvas, (x, dy2), (min(x + segment, dx2), dy2), color, thickness)
            for y in range(dy1, dy2, segment * 2):
                cv2.line(canvas, (dx1, y), (dx1, min(y + segment, dy2)), color, thickness)
                cv2.line(canvas, (dx2, y), (dx2, min(y + segment, dy2)), color, thickness)
        else:
            cv2.rectangle(canvas, (dx1, dy1), (dx2, dy2), color, thickness)
        if text:
            label_y = max(18, dy1 - 6)
            cv2.putText(
                canvas,
                text,
                (dx1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv2.LINE_AA,
            )

    def _draw_evaluation_zone(self, canvas: np.ndarray) -> None:
        assert self.viewport is not None
        zone = self.session.evaluation_zone
        if not zone or not zone.get("enabled", True):
            return
        boundary_y = horizontal_boundary_y(zone)
        if boundary_y is not None:
            _x, display_y = self.viewport.source_to_display((0.0, boundary_y))
            if display_y > 0:
                qualitative_end = min(display_y, canvas.shape[0])
                overlay = canvas.copy()
                overlay[:qualitative_end, :] = (
                    overlay[:qualitative_end, :].astype(np.float32) * 0.48
                ).astype(np.uint8)
                cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0.0, canvas)
            if 0 <= display_y < canvas.shape[0]:
                cv2.line(
                    canvas,
                    (0, display_y),
                    (canvas.shape[1] - 1, display_y),
                    LABEL_COLORS["evaluation_boundary"],
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    "QUANTITATIVE EVALUATION BELOW LINE (bottom-center y >= 350)",
                    (12, min(canvas.shape[0] - 10, display_y + 25)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    LABEL_COLORS["evaluation_boundary"],
                    2,
                    cv2.LINE_AA,
                )
            return

        if str(zone.get("type")) == "anchor_in_polygon":
            display_points = np.array(
                [
                    self.viewport.source_to_display(
                        (float(point[0]), float(point[1]))
                    )
                    for point in zone.get("points_xy", [])
                ],
                dtype=np.int32,
            )
            if len(display_points) >= 3:
                cv2.polylines(
                    canvas,
                    [display_points.reshape((-1, 1, 2))],
                    True,
                    LABEL_COLORS["evaluation_boundary"],
                    3,
                    cv2.LINE_AA,
                )

    def render(self) -> np.ndarray:
        assert self.image is not None and self.viewport is not None
        image_canvas = self.viewport.render_image(self.image)
        self._draw_evaluation_zone(image_canvas)
        annotation_map = self._annotation_map()
        selected_kind, selected_id = self.selected if self.selected else (None, None)

        if self.show_out_of_scope:
            for candidate in self.session.out_of_scope_candidates_for_frame(
                self.frame_id
            ):
                self._draw_box(
                    image_canvas,
                    candidate["bbox_xyxy"],
                    LABEL_COLORS["out_of_scope"],
                    "",
                    selected=False,
                    dashed=True,
                )

        for candidate in self.session.pending_candidates(self.frame_id):
            candidate_id = str(candidate["candidate_id"])
            sources = ",".join(candidate.get("model_labels", [])) or "?"
            confidence = float(candidate.get("representative_confidence", 0.0))
            is_selected = selected_kind == "candidate" and selected_id == candidate_id
            boundary_marker = (
                " BOUNDARY" if candidate.get("evaluation_zone_status") == "boundary" else ""
            )
            self._draw_box(
                image_canvas,
                candidate["bbox_xyxy"],
                LABEL_COLORS["pending"],
                (
                    f"PEND {sources} {confidence:.2f}{boundary_marker}"
                    if is_selected
                    else ""
                ),
                selected=is_selected,
                dashed=True,
            )

        for annotation_id, annotation in annotation_map.items():
            label = str(annotation.get("label", "person"))
            source_marker = "M" if annotation.get("source") == "manual" else "C"
            is_selected = selected_kind == "annotation" and selected_id == annotation_id
            short_label = {"person": "P", "hard_negative": "H", "ignore": "I"}.get(label, "?")
            self._draw_box(
                image_canvas,
                annotation["bbox_xyxy"],
                LABEL_COLORS.get(label, (255, 255, 255)),
                f"{source_marker}:{label}" if is_selected else short_label,
                selected=is_selected,
            )

        if self.drag_start is not None and self.drag_current is not None and self.add_mode:
            self._draw_box(
                image_canvas,
                [*self.drag_start, *self.drag_current],
                LABEL_COLORS[self.add_mode],
                f"NEW {self.add_mode}",
                selected=True,
            )

        counts = self.session.label_counts(self.frame_id)
        resolution = self.session.resolution(self.frame_id)
        status = str(self.frame_record.get("review_status", "not_started"))
        complete_count = self.session.completion_summary()["review_status_counts"]["completed"]
        timestamp = float(self.frame_record.get("timestamp_sec") or 0.0)
        header_color = (0, 110, 0) if status == "completed" else (25, 25, 25)
        canvas = np.full(
            (image_canvas.shape[0] + HEADER_HEIGHT, image_canvas.shape[1], 3),
            25,
            dtype=np.uint8,
        )
        canvas[HEADER_HEIGHT:, :] = image_canvas
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], HEADER_HEIGHT), header_color, -1)
        line1 = (
            f"{self.current_position + 1}/{len(self.session.frame_ids)} | "
            f"frame {self.frame_record['frame_index']} | {timestamp:.3f}s | status={status} | "
            f"completed={complete_count}/{len(self.session.frame_ids)} | zoom={self.viewport.zoom:.2f}x"
        )
        line2 = (
            f"PERSON={counts['person']} HARD_NEG={counts['hard_negative']} "
            f"IGNORE={counts['ignore']} PENDING={resolution['pending_candidate_count']} "
            f"QUAL_ONLY={resolution['out_of_scope_candidate_count']} "
            f"BOUNDARY={resolution['boundary_candidate_count']}"
        )
        mode_text = f"ADD MODE: {self.add_mode}" if self.add_mode else "SELECT MODE"
        line3 = (
            f"{mode_text} | 1/P person  2/H hard-neg  3/I ignore  0/X reject  "
            f"A/G/J add  C complete  V gray-box toggle  N/B next  K incomplete  U undo  Q quit"
        )
        zone_text = evaluation_zone_label(self.session.evaluation_zone)
        cv2.putText(canvas, line1, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, line2, (14, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, line3, (14, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, zone_text[:105], (14, 99), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, self.message[:170], (14, 113), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def mouse_callback(self, event: int, x: int, y: int, flags: int, _userdata: Any) -> None:
        assert self.viewport is not None
        image_y = y - HEADER_HEIGHT
        outside_image = image_y < 0 or image_y >= self.viewport.display_height
        if outside_image:
            if event == cv2.EVENT_MBUTTONUP:
                self.pan_anchor_display = None
                self.pan_anchor_center = None
            if event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
                image_y = min(max(image_y, 0), self.viewport.display_height - 1)
            else:
                return
        self.cursor_display = (x, image_y)
        source_point = self.viewport.display_to_source((x, image_y))

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.add_mode:
                self.drag_start = source_point
                self.drag_current = source_point
            else:
                self.selected = self._hit_test(source_point)
                self.message = "Selected box." if self.selected else "No box at cursor."
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drag_start is not None:
                self.drag_current = source_point
            if self.pan_anchor_display is not None and self.pan_anchor_center is not None:
                dx_display = x - self.pan_anchor_display[0]
                dy_display = image_y - self.pan_anchor_display[1]
                crop_x1, crop_y1, crop_x2, crop_y2 = self.viewport.crop
                dx_source = -dx_display / self.viewport.display_width * (crop_x2 - crop_x1)
                dy_source = -dy_display / self.viewport.display_height * (crop_y2 - crop_y1)
                self.viewport.center_x = self.pan_anchor_center[0] + dx_source
                self.viewport.center_y = self.pan_anchor_center[1] + dy_source
                self.viewport._clamp_center()
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            self.drag_current = source_point
            box = normalize_xyxy([*self.drag_start, *self.drag_current])
            label = str(self.add_mode)
            self.drag_start = None
            self.drag_current = None
            self.add_mode = None
            self._add_manual_box(box, label)
        elif event == cv2.EVENT_MBUTTONDOWN:
            self.pan_anchor_display = (x, image_y)
            self.pan_anchor_center = (float(self.viewport.center_x), float(self.viewport.center_y))
        elif event == cv2.EVENT_MBUTTONUP:
            self.pan_anchor_display = None
            self.pan_anchor_center = None
        elif event == cv2.EVENT_MOUSEWHEEL:
            try:
                delta = cv2.getMouseWheelDelta(flags)
            except Exception:
                delta = 1 if flags > 0 else -1
            factor = 1.25 if delta > 0 else 0.8
            self.viewport.set_zoom_at(self.viewport.zoom * factor, (x, image_y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = self._hit_test(source_point)
            if hit:
                self.selected = hit
                self._label_selected("hard_negative")

    def handle_key(self, key: int) -> bool:
        assert self.viewport is not None
        key_low = key & 0xFF
        if key_low in (ord("q"), 27):
            if key_low == 27 and self.add_mode:
                self.add_mode = None
                self.drag_start = None
                self.drag_current = None
                self.message = "Add mode cancelled."
                return True
            self.session.save()
            return False
        if key_low in (ord("1"), ord("p")):
            self._label_selected("person")
        elif key_low in (ord("2"), ord("h")):
            self._label_selected("hard_negative")
        elif key_low in (ord("3"), ord("i")):
            self._label_selected("ignore")
        elif key_low in (ord("0"), ord("x"), ord("r"), 127):
            self._reject_or_delete_selected()
        elif key_low == ord("a"):
            self.add_mode = "person"
            self.message = "Drag a box around one missed real person."
        elif key_low == ord("g"):
            self.add_mode = "hard_negative"
            self.message = "Drag a box around an advertisement/photo/reflection person."
        elif key_low == ord("j"):
            self.add_mode = "ignore"
            self.message = "Drag an ignore region; use sparingly."
        elif key_low in (ord("n"), ord(" ")) or key in (2555904, 65363):
            self._change_frame(1)
        elif key_low == ord("b") or key in (2424832, 65361):
            self._change_frame(-1)
        elif key_low == ord("k"):
            self._next_incomplete()
        elif key_low == ord("c"):
            self._complete_current()
        elif key_low == ord("o"):
            self._reopen_current()
        elif key_low == ord("u"):
            self._undo()
        elif key_low == ord("s"):
            exports = self.session.save()
            self.message = f"Saved: {Path(exports['ground_truth_json']).name}"
        elif key_low == ord("v"):
            self.show_out_of_scope = not self.show_out_of_scope
            self.message = (
                "Qualitative-only gray candidates shown."
                if self.show_out_of_scope
                else "Qualitative-only gray candidates hidden."
            )
        elif key_low in (ord("+"), ord("=")):
            self.viewport.set_zoom_at(self.viewport.zoom * 1.25, self.cursor_display)
        elif key_low in (ord("-"), ord("_")):
            self.viewport.set_zoom_at(self.viewport.zoom * 0.8, self.cursor_display)
        elif key_low == ord("f"):
            self.viewport.fit()
            self.message = "View fitted to the full frame."
        elif key in (2490368, 65362):
            self.viewport.pan_source(0.0, -self.viewport.image_height * 0.08 / self.viewport.zoom)
        elif key in (2621440, 65364):
            self.viewport.pan_source(0.0, self.viewport.image_height * 0.08 / self.viewport.zoom)
        elif key_low == ord("?"):
            self.message = "Mouse: left select, right quick hard-neg, wheel zoom, middle-drag pan. Keys shown above."
        return True

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)
        assert self.viewport is not None
        try:
            running = True
            while running:
                cv2.imshow(WINDOW_NAME, self.render())
                key = cv2.waitKeyEx(30)
                if key != -1:
                    running = self.handle_key(key)
                try:
                    visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
                    if visible < 1:
                        self.session.save()
                        break
                except cv2.error:
                    break
        finally:
            try:
                self.session.save()
            finally:
                cv2.destroyAllWindows()
        summary = self.session.completion_summary()
        print("Annotation session closed.")
        print(summary)
        if summary["review_status_counts"].get("completed", 0) == len(self.session.frame_ids):
            print(f"All {len(self.session.frame_ids)} frames are complete. Next: run_v2_2_evaluate.bat")
        else:
            print("Resume later with run_v2_2_annotate.bat")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Review C/D candidate boxes and create human ground truth for 24 frames."
    )
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--max-display-width", type=int, default=1600)
    parser.add_argument("--max-display-height", type=int, default=800)
    parser.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="Start near this source-video frame index; otherwise resume the first incomplete frame.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.is_dir():
        raise FileNotFoundError(
            f"V2.2 dataset not found: {dataset}\nRun run_v2_2_prepare.bat first."
        )
    app = AnnotationApp(
        dataset_directory=dataset,
        max_display_width=args.max_display_width,
        max_display_height=args.max_display_height,
        start_frame_index=args.start_frame,
    )
    app.run()


if __name__ == "__main__":
    main()
