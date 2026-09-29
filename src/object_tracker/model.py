"""Only this module knows Ultralytics result objects."""

import cv2
import numpy as np

from .types import Detection

def load_model(checkpoint: str, query: str):
    from ultralytics import YOLOE

    model = YOLOE(checkpoint)
    model.set_classes([query])
    return model


def track_frame(model, frame: np.ndarray, device: str, confidence: float):
    # persist=True is essential because we feed frames individually to avoid buffering video.
    results = model.track(frame, persist=True, conf=confidence, imgsz=640,
                          device=device, verbose=False, tracker="botsort.yaml")
    return extract_detections(results[0], frame.shape[:2])


def extract_detections(result, frame_shape: tuple[int, int]) -> list[Detection]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
    # Ultralytics supplies mask polygons in original-image coordinates. Resizing
    # masks.data directly can stretch letterbox padding into the video frame.
    polygons = result.masks.xy if result.masks is not None else None
    height, width = frame_shape
    detections = []
    for index, (box, confidence, track_id) in enumerate(zip(coordinates, confidences, ids)):
        mask = None
        if polygons is not None and index < len(polygons) and len(polygons[index]) >= 3:
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [np.rint(polygons[index]).astype(np.int32)], 1)
            mask = mask.astype(bool)
        detections.append(Detection(tuple(float(v) for v in box), float(confidence),
                                    track_id, mask))
    return detections
