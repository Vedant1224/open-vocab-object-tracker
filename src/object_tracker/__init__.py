"""Local open-vocabulary object tracking."""

from .detector import DEFAULT_MODEL, MODEL_OPTIONS
from .pipeline import run_tracking
from .prompt_ensemble import (
    COCO_BASE_CLASSES,
    DETECTION_TEMPLATES,
    compute_prototype_embedding,
    format_article,
    generate_prompts,
    is_base_category,
)
from .types import TrackingResult

__all__ = [
    "run_tracking",
    "TrackingResult",
    "DEFAULT_MODEL",
    "MODEL_OPTIONS",
    "COCO_BASE_CLASSES",
    "DETECTION_TEMPLATES",
    "compute_prototype_embedding",
    "format_article",
    "generate_prompts",
    "is_base_category",
]
