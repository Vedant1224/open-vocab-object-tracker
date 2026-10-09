"""Target selection and tracking association algorithms."""

import logging

from .trajectory import iou
from .types import Detection

log = logging.getLogger(__name__)


def select_target(detections: list[Detection], target_id: int | None,
                  previous_box: tuple[float, float, float, float] | None,
                  missed_frames: int = 0) -> Detection | None:
    if not detections:
        return None

    if target_id is not None:
        exact = next((d for d in detections if d.track_id == target_id), None)
        if exact is not None:
            return exact

    if previous_box is None:
        return max(detections, key=lambda d: d.confidence) if target_id is None else None

    # This is local association over a short gap, not appearance re-identification.
    if missed_frames > 2:
        return None

    ranked = sorted(((iou(d.bbox_xyxy, previous_box), d) for d in detections),
                    key=lambda item: item[0], reverse=True)

    best_score, best = ranked[0]
    if best_score < 0.5 or (len(ranked) > 1 and best_score - ranked[1][0] < 0.1):
        return None

    return best
