"""Only this module knows Ultralytics result objects."""

import logging

import numpy as np

from .types import Detection

log = logging.getLogger(__name__)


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
    masks = result.masks.data.cpu().numpy() if result.masks is not None else None
    height, width = frame_shape
    detections = []
    for index, (box, confidence, track_id) in enumerate(zip(coordinates, confidences, ids)):
        mask = None
        if masks is not None and index < len(masks):
            import cv2

            mask = masks[index] > 0.5
            if mask.shape != (height, width):
                mask = cv2.resize(mask.astype(np.uint8), (width, height),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        detections.append(Detection(tuple(float(v) for v in box), float(confidence),
                                    track_id, mask))
    return detections
