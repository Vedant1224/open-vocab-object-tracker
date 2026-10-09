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


class KalmanBoxTracker:
    """Kalman filter for bounding box tracking parameterized by continuous time delta."""

    def __init__(self, bbox_xyxy: tuple[float, float, float, float]):
        x1, y1, x2, y2 = bbox_xyxy
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        cx = float(x1) + w / 2.0
        cy = float(y1) + h / 2.0

        # State: [cx, cy, w, h, vx, vy, vw, vh]
        self.state = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # State covariance P
        self.P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0]).astype(np.float64)

        # Measurement matrix H (observes [cx, cy, w, h])
        self.H = np.zeros((4, 8), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0

        # Measurement noise covariance R
        self.R = np.diag([1.0, 1.0, 1.0, 1.0]).astype(np.float64)

    def predict(self, dt: float) -> tuple[float, float, float, float]:
        """Advance the state using the kinematic motion model with time delta dt."""
        dt = max(float(dt), 1e-4)

        # Transition matrix F(dt)
        F = np.eye(8, dtype=np.float64)
        F[0, 4] = dt
        F[1, 5] = dt
        F[2, 6] = dt
        F[3, 7] = dt

        # Process noise covariance Q(dt)
        q_pos = 1.0 * dt
        q_vel = 10.0 * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_pos, q_vel, q_vel, q_vel, q_vel]).astype(np.float64)

        # State and covariance prediction
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

        # Keep dimensions positive
        self.state[2] = max(1.0, self.state[2])
        self.state[3] = max(1.0, self.state[3])

        return self.get_bbox()

    def update(self, bbox_xyxy: tuple[float, float, float, float]) -> None:
        """Update state estimate with a measured bounding box."""
        x1, y1, x2, y2 = bbox_xyxy
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))
        cx = float(x1) + w / 2.0
        cy = float(y1) + h / 2.0

        z = np.array([cx, cy, w, h], dtype=np.float64)

        # Innovation (measurement residual)
        y = z - (self.H @ self.state)

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Updated state and covariance
        self.state = self.state + (K @ y)
        I = np.eye(8, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P

        self.state[2] = max(1.0, self.state[2])
        self.state[3] = max(1.0, self.state[3])

    def get_bbox(self) -> tuple[float, float, float, float]:
        cx, cy, w, h = self.state[:4]
        x1 = cx - w / 2.0
        y1 = cy - h / 2.0
        x2 = cx + w / 2.0
        y2 = cy + h / 2.0
        return (float(x1), float(y1), float(x2), float(y2))


def warp_mask(mask: np.ndarray | None,
              src_box: tuple[float, float, float, float],
              dst_box: tuple[float, float, float, float],
              frame_shape: tuple[int, int]) -> np.ndarray | None:
    """Warp previous segmentation mask to fit the new predicted bounding box."""
    if mask is None or not np.any(mask):
        return None

    height, width = frame_shape
    sx1, sy1, sx2, sy2 = [int(round(v)) for v in src_box]
    dx1, dy1, dx2, dy2 = [int(round(v)) for v in dst_box]

    m_h, m_w = mask.shape[:2]
    sx1, sx2 = max(0, min(sx1, m_w)), max(0, min(sx2, m_w))
    sy1, sy2 = max(0, min(sy1, m_h)), max(0, min(sy2, m_h))
    if sx2 <= sx1 or sy2 <= sy1:
        return None

    src_patch = mask[sy1:sy2, sx1:sx2]
    if not np.any(src_patch):
        return None

    target_w = dx2 - dx1
    target_h = dy2 - dy1
    if target_w <= 0 or target_h <= 0:
        return None

    cdx1, cdx2 = max(0, min(dx1, width)), max(0, min(dx2, width))
    cdy1, cdy2 = max(0, min(dy1, height)), max(0, min(dy2, height))
    if cdx2 <= cdx1 or cdy2 <= cdy1:
        return None

    resized_patch = cv2.resize(
        src_patch.astype(np.uint8),
        (target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    )

    ox1 = max(0, -dx1)
    oy1 = max(0, -dy1)
    ox2 = ox1 + (cdx2 - cdx1)
    oy2 = oy1 + (cdy2 - cdy1)

    cropped_patch = resized_patch[oy1:oy2, ox1:ox2]

    dst_mask = np.zeros((height, width), dtype=bool)
    dst_mask[cdy1:cdy2, cdx1:cdx2] = cropped_patch > 0
    return dst_mask
