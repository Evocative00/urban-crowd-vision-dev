"""Print annotation progress for a V2.2 dataset without launching the GUI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.v2_2_annotation import AnnotationSession


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "v2_2_eval" / "crossing_v2_2_24f"


def main() -> None:
    parser = argparse.ArgumentParser(description="Show V2.2 annotation progress.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    session = AnnotationSession(Path(args.dataset))
    summary = session.completion_summary()
    frame_rows = []
    for frame_id in session.frame_ids:
        frame = session.frame(frame_id)
        resolution = session.resolution(frame_id)
        counts = session.label_counts(frame_id)
        frame_rows.append(
            {
                "frame_id": frame_id,
                "frame_index": frame["frame_index"],
                "status": frame.get("review_status"),
                "person": counts["person"],
                "hard_negative": counts["hard_negative"],
                "ignore": counts["ignore"],
                "pending": resolution["pending_candidate_count"],
                "qualitative_only": resolution["out_of_scope_candidate_count"],
                "boundary": resolution["boundary_candidate_count"],
            }
        )
    payload = {"summary": summary, "frames": frame_rows}
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    print("V2.2 annotation status")
    print("=" * 78)
    print(summary)
    print("-" * 78)
    print(
        f"{'Frame':>6}  {'Status':<12} {'Person':>6} {'Hard':>5} "
        f"{'Ignore':>6} {'Pending':>7} {'Qual':>6} {'Bound':>6}"
    )
    for row in frame_rows:
        print(
            f"{row['frame_index']:>6}  {str(row['status']):<12} "
            f"{row['person']:>6} {row['hard_negative']:>5} "
            f"{row['ignore']:>6} {row['pending']:>7} "
            f"{row['qualitative_only']:>6} {row['boundary']:>6}"
        )


if __name__ == "__main__":
    main()
