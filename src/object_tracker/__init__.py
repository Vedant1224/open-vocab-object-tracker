"""Local open-vocabulary object tracking."""

from .detector import DEFAULT_MODEL, MODEL_OPTIONS
from .pipeline import run_tracking
from .types import TrackingResult

__all__ = ["run_tracking", "TrackingResult", "DEFAULT_MODEL", "MODEL_OPTIONS"]
