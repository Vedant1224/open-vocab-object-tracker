"""Local open-vocabulary object tracking."""

from .detector import DEFAULT_MODEL, MODEL_OPTIONS
from .feature_store import FeatureStore, TrackProfile, extract_appearance_feature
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
    "FeatureStore",
    "TrackProfile",
    "extract_appearance_feature",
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
