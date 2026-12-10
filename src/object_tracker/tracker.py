"""Target selection and tracking association algorithms."""

import logging

import cv2
import numpy as np

from .trajectory import iou
from .types import Detection

log = logging.getLogger(__name__)


def select_target(detections: list[Detection], target_id: int | None,
                  previous_box: tuple[float, float, float, float] | None,
                  missed_frames: int = 0,
                  acquire_confidence: float | None = None,
                  max_gap_frames: int = 2,
                  preferred_id: int | None = None,
                  allow_reacquire: bool = True) -> Detection | None:
    if not detections:
        return None

    if target_id is not None:
        exact = next((d for d in detections if d.track_id == target_id), None)
        if exact is not None:
            return exact

    if previous_box is None:
        if target_id is not None:
            return None
        if preferred_id is not None:
            preferred = next(
                (
                    d for d in detections
                    if d.track_id == preferred_id
                    and (acquire_confidence is None or d.confidence >= acquire_confidence)
                ),
                None,
            )
            if preferred is not None:
                return preferred
            if not allow_reacquire:
                return None
        candidates = [d for d in detections if acquire_confidence is None or d.confidence >= acquire_confidence]
        return max(candidates, key=lambda d: d.confidence) if candidates else None

    # This is local association over a short gap, not appearance re-identification.
    if missed_frames > max_gap_frames:
        return None

    ranked = sorted(((iou(d.bbox_xyxy, previous_box), d) for d in detections),
                    key=lambda item: item[0], reverse=True)

    best_score, best = ranked[0]
    if best_score < 0.5 or (len(ranked) > 1 and best_score - ranked[1][0] < 0.1):
        return None

    return best


def extract_feature_points(gray: np.ndarray, bbox_xyxy: tuple[float, float, float, float],
                           mask: np.ndarray | None = None, max_corners: int = 40,
                           win_size: tuple[int, int] = (15, 15)) -> np.ndarray | None:
    """Find Shi-Tomasi corner points strictly inside the target mask or bounding box."""
    # hi prof. shi :) inventing an algorithm is so cool

    height, width = gray.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        return None

    search_roi = np.zeros((height, width), dtype=np.uint8)
    clean_mask: np.ndarray | None = None
    if mask is not None and np.any(mask):
        clean_mask = mask.astype(np.uint8)
        if clean_mask.shape[:2] != (height, width):
            clean_mask = cv2.resize(clean_mask, (width, height), interpolation=cv2.INTER_NEAREST)

        # Erode mask so the LK window stays strictly inside the foreground
        k_w = max(3, win_size[0] if win_size[0] % 2 != 0 else win_size[0] + 1)
        k_h = max(3, win_size[1] if win_size[1] % 2 != 0 else win_size[1] + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_w, k_h))
        eroded = cv2.erode(clean_mask, kernel, iterations=1)

        if np.count_nonzero(eroded) >= 30:
            search_roi[eroded > 0] = 255
        else:
            search_roi[clean_mask > 0] = 255
    else:
        # Inset bbox to avoid boundary contamination with background
        margin_x = int((x2 - x1) * 0.15)
        margin_y = int((y2 - y1) * 0.15)
        ix1, ix2 = x1 + margin_x, x2 - margin_x
        iy1, iy2 = y1 + margin_y, y2 - margin_y
        if ix2 > ix1 and iy2 > iy1:
            search_roi[iy1:iy2, ix1:ix2] = 255
        else:
            search_roi[y1:y2, x1:x2] = 255

    points = cv2.goodFeaturesToTrack(
        gray, maxCorners=max_corners, qualityLevel=0.01,
        minDistance=4, mask=search_roi
    )

    # If eroded mask had too little texture, try un-eroded mask with lower threshold
    if points is None and clean_mask is not None:
        un_eroded_roi = np.zeros((height, width), dtype=np.uint8)
        un_eroded_roi[clean_mask > 0] = 255
        points = cv2.goodFeaturesToTrack(
            gray, maxCorners=max_corners, qualityLevel=0.005,
            minDistance=3, mask=un_eroded_roi
        )

    # Fallback: sample points strictly inside foreground pixels
    if points is None:
        foreground_indices = np.argwhere(search_roi > 0)
        if len(foreground_indices) > 0:
            step = max(1, len(foreground_indices) // min(max_corners, 16))
            chosen = foreground_indices[::step][:max_corners]
            pts = np.stack([chosen[:, 1], chosen[:, 0]], axis=-1).reshape(-1, 1, 2)
            points = pts.astype(np.float32)
        else:
            xs = np.linspace(x1 + (x2 - x1) * 0.3, x2 - (x2 - x1) * 0.3, 3)
            ys = np.linspace(y1 + (y2 - y1) * 0.3, y2 - (y2 - y1) * 0.3, 3)
            grid_x, grid_y = np.meshgrid(xs, ys)
            points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1).reshape(-1, 1, 2).astype(np.float32)

    return np.ascontiguousarray(points, dtype=np.float32)


def track_optical_flow(prev_gray: np.ndarray, curr_gray: np.ndarray,
                       points: np.ndarray | None,
                       win_size: tuple[int, int] = (15, 15)) -> tuple[float, float, np.ndarray | None]:
    """Calculate median (dx, dy) displacement between consecutive grayscale frames using LK optical flow."""
    if points is None or len(points) == 0:
        return 0.0, 0.0, None

    pts = np.ascontiguousarray(points, dtype=np.float32)
    if pts.ndim == 2:
        pts = pts.reshape(-1, 1, 2)

    next_pts = np.empty_like(pts)
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, pts, next_pts,
        winSize=win_size, maxLevel=3,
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
