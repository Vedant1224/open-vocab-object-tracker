"""YOLOE model checkpoints, loading, inference, and mask extraction."""

import cv2
import numpy as np

from .types import Detection

DEFAULT_MODEL = "yoloe-26s-seg.pt"

# Only use text-prompted segmentation checkpoints.
# Prompt-free models cannot be used with set_classes([query]).
MODEL_OPTIONS = {
    "yoloe-26n-seg.pt": "26n · fastest",
    "yoloe-26s-seg.pt": "26s · balanced (default)",
    "yoloe-26m-seg.pt": "26m · stronger, slower",
    "yoloe-26l-seg.pt": "26l · larger, slower",
    "yoloe-26x-seg.pt": "26x · largest, slowest",
    "yoloe-11s-seg.pt": "11s · alternate text encoder",
    "yoloe-11m-seg.pt": "11m · alternate encoder, larger",
    "yoloe-11l-seg.pt": "11l · alternate encoder, largest",
}


def load_model(checkpoint: str, query: str, ensemble: bool = True):
    from ultralytics import YOLOE
    from .prompt_ensemble import compute_prototype_embedding, generate_prompts, is_base_category

    model = YOLOE(checkpoint)

    if ensemble and not is_base_category(query):
        prompts = generate_prompts(query)
        prototype_embedding = compute_prototype_embedding(model, prompts)
        model.set_classes([query], prototype_embedding)
    else:
        model.set_classes([query])

    return model


def track_frame(model, frame: np.ndarray, device: str, confidence: float):
    # Use persist=True because we feed frames individually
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

        bbox_xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        detections.append(Detection(bbox_xyxy, float(confidence), track_id, mask))

    return detections
