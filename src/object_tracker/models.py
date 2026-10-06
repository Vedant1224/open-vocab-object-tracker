"""Text-prompted YOLOE checkpoints exposed by the local app."""

DEFAULT_MODEL = "yoloe-26s-seg.pt"

# Keep this list to text-prompted segmentation checkpoints: prompt-free weights
# cannot be used with the set_classes([query]) path in this project.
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
