"""YOLOE model checkpoints, loading, inference, and mask extraction."""

import cv2
import numpy as np

from .feature_store import extract_appearance_feature, extract_deep_features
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


def _ensure_feature_hook(model) -> None:
    """Attach a one-time pre-hook on the detection head to capture 4D spatial FPN feature maps."""
    if getattr(model, "_spatial_feats_hooked", False) or not hasattr(model, "add_callback"):
        return

    def _on_predict_start(predictor) -> None:
        predictor._spatial_feats = None
        if getattr(predictor, "_spatial_feats_hook", None) is not None:
            return
        
        layers = getattr(getattr(getattr(predictor, "model", None), "model", None), "model", None)
        if layers is None:
            return

        def _pre_hook(_module, inp) -> None:
            tensors = inp[0] if isinstance(inp[0], (list, tuple)) else inp
            predictor._spatial_feats = [
                t.detach() for t in tensors if hasattr(t, "ndim") and t.ndim == 4
            ]

        predictor._spatial_feats_hook = layers[-1].register_forward_pre_hook(_pre_hook)

    model.add_callback("on_predict_start", _on_predict_start)
    model._spatial_feats_hooked = True


def track_frame(model, frame: np.ndarray, device: str, confidence: float):
    _ensure_feature_hook(model)
    # Use persist=True because we feed frames individually
    results = model.track(frame, persist=True, conf=confidence, imgsz=640,
                          device=device, verbose=False, tracker="botsort.yaml")
    feat_maps = getattr(getattr(model, "predictor", None), "_spatial_feats", None)
    return extract_detections(results[0], frame.shape[:2], frame=frame, feature_maps=feat_maps)


def extract_detections(
    result,
    frame_shape: tuple[int, int],
    frame: np.ndarray | None = None,
    feature_maps=None,
) -> list[Detection]:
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
    masks: list[np.ndarray | None] = []
    for index in range(len(boxes)):
        mask = None
        if polygons is not None and index < len(polygons) and len(polygons[index]) >= 3:
            mask_canvas = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask_canvas, [np.rint(polygons[index]).astype(np.int32)], 1)
            mask = mask_canvas.astype(bool)
        masks.append(mask)

    deep_features = (
        extract_deep_features(feature_maps, coordinates, frame_shape, masks=masks)
        if frame is not None and feature_maps is not None
        else [None] * len(boxes)
    )
    
    detections = []
    for box, confidence, track_id, mask, deep_feat in zip(
        coordinates, confidences, ids, masks, deep_features
    ):
        bbox_xyxy = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        feature = (
            extract_appearance_feature(frame, bbox_xyxy, mask, deep_feature=deep_feat)
            if frame is not None
            else None
        )
        detections.append(Detection(bbox_xyxy, float(confidence), track_id, mask, feature=feature))

    return detections
