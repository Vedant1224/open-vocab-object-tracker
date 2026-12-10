import cv2
import numpy as np

from .trajectory import trajectory_segments
from .types import Detection, ObjectObservation


def annotate(frame: np.ndarray, query: str, detection: Detection | None,
             observations: list[ObjectObservation],
             color: tuple[int, int, int] = (84, 215, 75)) -> np.ndarray:
    canvas = frame.copy()
    for segment in trajectory_segments(observations, max_gap_frames=2):
        points = np.array(segment[-80:], dtype=np.int32)
        if len(points) > 1:
            cv2.polylines(canvas, [points], False, color, 2, cv2.LINE_AA)
    if detection is not None:
        if detection.mask is not None and np.any(detection.mask):
            overlay = canvas.copy()
            overlay[detection.mask] = color
            canvas = cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0)
            contours, _ = cv2.findContours(detection.mask.astype(np.uint8),
                                           cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 2)
        x1, y1, x2, y2 = (int(v) for v in detection.bbox_xyxy)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        if observations:
            x, y = (int(v) for v in observations[-1].centroid)
            cv2.circle(canvas, (x, y), 5, color, -1)
        label = (f"{query}  estimated" if detection.source == "optical_flow"
                 else f"{query}  {detection.confidence:.2f}")
        if detection.track_id is not None:
            label += f"  ID {detection.track_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size, _ = cv2.getTextSize(label, font, 0.55, 1)
        x_label = max(3, min(x1, canvas.shape[1] - text_size[0] - 9))
        y_label = y1 - 8 if y1 > 30 else min(canvas.shape[0] - 8, y1 + 23)
        cv2.rectangle(canvas, (x_label - 2, y_label - text_size[1] - 5),
                      (x_label + text_size[0] + 6, y_label + 5), (20, 30, 20), -1)
        cv2.putText(canvas, label, (x_label + 2, y_label), font,
                    0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def annotate_many(frame: np.ndarray, query: str, detections: list[Detection],
                  tracks: dict[str, list[ObjectObservation]]) -> np.ndarray:
    """Draw every detector-confirmed identity on the same frame."""
    canvas = frame.copy()
    palette = ((84, 215, 75), (250, 170, 40), (230, 80, 180), (80, 210, 230),
               (180, 130, 250), (50, 160, 255))
    for detection in detections:
        if detection.track_id is None:
            continue
        canvas = annotate(canvas, query, detection, tracks[str(detection.track_id)],
                          palette[detection.track_id % len(palette)])
    return canvas
