"""Target selection and tracking association algorithms."""

import logging

import cv2
import numpy as np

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


def extract_feature_points(gray: np.ndarray, bbox_xyxy: tuple[float, float, float, float],
                           mask: np.ndarray | None = None, max_corners: int = 40) -> np.ndarray | None:
    """Find Shi-Tomasi corner points inside the target mask or bounding box."""
    # hi prof. shi :) inventing an algorithm is so cool

    height, width = gray.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None

    search_roi = np.zeros((height, width), dtype=np.uint8)
    if mask is not None and np.any(mask):
        m = mask
        if m.shape[:2] != (height, width):
            m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        search_roi[m] = 255
    else:
        search_roi[y1:y2, x1:x2] = 255

    points = cv2.goodFeaturesToTrack(
        gray, maxCorners=max_corners, qualityLevel=0.01,
        minDistance=4, mask=search_roi
    )

    # If mask region had too little texture, fallback to bounding box
    if points is None and mask is not None:
        search_roi = np.zeros((height, width), dtype=np.uint8)
        search_roi[y1:y2, x1:x2] = 255
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=max_corners, qualityLevel=0.01,
            minDistance=4, mask=search_roi
        )

    # If still no corners found, place a small fallback grid inside the bbox
    if points is None:
        xs = np.linspace(x1 + (x2 - x1) * 0.25, x2 - (x2 - x1) * 0.25, 3)
        ys = np.linspace(y1 + (y2 - y1) * 0.25, y2 - (y2 - y1) * 0.25, 3)
        grid_x, grid_y = np.meshgrid(xs, ys)
        points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1).reshape(-1, 1, 2).astype(np.float32)

    return np.ascontiguousarray(points, dtype=np.float32)


def track_optical_flow(prev_gray: np.ndarray, curr_gray: np.ndarray,
                       points: np.ndarray | None) -> tuple[float, float, np.ndarray | None]:
    """Calculate median (dx, dy) displacement between consecutive grayscale frames."""
    if points is None or len(points) == 0:
        return 0.0, 0.0, None

    pts = np.ascontiguousarray(points, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts.reshape(-1, 1, 2)

    next_pts = np.empty_like(pts)
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, next_pts,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    )

    if next_pts is None or status is None:
        return 0.0, 0.0, None

    valid = status.ravel() == 1
    if not np.any(valid):
        return 0.0, 0.0, None

    valid_prev = pts[valid].reshape(-1, 2)
    valid_next = next_pts[valid].reshape(-1, 2)

    displacements = valid_next - valid_prev
    dx = float(np.median(displacements[:, 0]))
    dy = float(np.median(displacements[:, 1]))

    return dx, dy, valid_next.reshape(-1, 1, 2)


def translate_bbox(bbox: tuple[float, float, float, float], dx: float, dy: float,
                   frame_shape: tuple[int, int]) -> tuple[float, float, float, float]:
    """Translate bounding box by (dx, dy) and clamp to frame boundaries."""
    height, width = frame_shape
    x1, y1, x2, y2 = bbox

    nx1 = x1 + dx
    ny1 = y1 + dy
    nx2 = x2 + dx
    ny2 = y2 + dy

    # Clamp coordinates while ensuring box dimensions remain valid (> 1px)
    nx1 = max(0.0, min(float(width) - 1.0, nx1))
    ny1 = max(0.0, min(float(height) - 1.0, ny1))
    nx2 = max(nx1 + 1.0, min(float(width), nx2))
    ny2 = max(ny1 + 1.0, min(float(height), ny2))
    return (float(nx1), float(ny1), float(nx2), float(ny2))


def translate_mask(mask: np.ndarray | None, dx: float, dy: float,
                   frame_shape: tuple[int, int]) -> np.ndarray | None:
    """Rigidly translate mask by (dx, dy) without shape distortion."""
    if mask is None or not np.any(mask):
        return None

    height, width = frame_shape
    m = mask
    if m.shape[:2] != (height, width):
        m = cv2.resize(m.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0

    M = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    src_mask = np.ascontiguousarray(m.astype(np.uint8))
    translated = cv2.warpAffine(
        src_mask, M, (int(width), int(height)), flags=cv2.INTER_NEAREST
    )
    if not np.any(translated):
        return None
    return translated > 0
