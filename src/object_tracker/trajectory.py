import cv2
import numpy as np

from .types import ObjectObservation


def bbox_centroid(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def mask_centroid(mask: np.ndarray | None) -> tuple[float, float] | None:
    if mask is None or mask.ndim != 2 or not np.any(mask):
        return None
    moments = cv2.moments(mask.astype(np.uint8))
    if moments["m00"] == 0:
        return None
    return (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])


def trajectory_segments(observations: list[ObjectObservation], max_gap_frames: int = 2):
    """Return connected paths; missing frames split long gaps."""
    segments: list[list[tuple[float, float]]] = []
    previous = None
    for observation in observations:
        if previous is None or observation.frame_index - previous > max_gap_frames:
            segments.append([])
        segments[-1].append(observation.centroid)
        previous = observation.frame_index
    return segments


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union else 0.0
