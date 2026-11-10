"""Consolidated utilities for hardware device management, video I/O, and results serialization."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import cv2

from .types import ObjectObservation, TrackingResult

log = logging.getLogger(__name__)


# region Device Selection

def choose_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    if requested not in {"auto", "mps"}:
        raise ValueError("Device must be auto, mps, or cpu")

    try:
        import torch

        if torch.backends.mps.is_available():
            # MPS may be available but not functional.
            # Verify with a small tensor operation.
            x = torch.ones((2, 2), device="mps")
            if float((x @ x).sum().cpu()) == 8.0:
                return "mps"
    except Exception as exc:
        log.warning("MPS probe failed (%s); using CPU", exc)

    if requested == "mps":
        log.warning("MPS requested but unavailable; using CPU")

    return "cpu"


def is_mps_failure(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(term in message for term in ("mps", "metal", "placeholder storage", "not implemented for 'mps'"))

# endregion


# region Video I/O Helpers

def timestamp_seconds(frame_index: int, fps: float) -> float:
    if fps <= 0:
        raise ValueError("FPS must be positive")
    return frame_index / fps


def safe_fps(value: float) -> float:
    return value if 1 <= value <= 240 else 30.0


def compute_scaled_dimensions(width: int, height: int, max_height: int | None = None) -> tuple[int, int]:
    if max_height is None or max_height <= 0 or height <= max_height:
        return width, height

    scale = max_height / float(height)
    new_width = max(2, int(round(width * scale)))
    new_height = max(2, int(round(height * scale)))

    # Ensure even dimensions for video codec compatibility
    if new_width % 2 != 0:
        new_width -= 1
    if new_height % 2 != 0:
        new_height -= 1

    return new_width, new_height


def open_video(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    
    return capture


def make_writer(path: Path, fps: float, size: tuple[int, int]):
    for codec in ("avc1", "mp4v"):
        fourcc_fn = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
        fourcc = fourcc_fn(*codec) if fourcc_fn else 0
        writer = cv2.VideoWriter(str(path), fourcc, fps, size)

        if writer.isOpened():
            return writer
        writer.release()

    raise RuntimeError(f"Cannot create output video: {path}")

# endregion


# region Result Persistence

def add_observation(result: TrackingResult, observation: ObjectObservation) -> None:
    result.observations.append(observation)
    if observation.source == "detector":
        result.last_seen_frame = observation.frame_index
        result.last_seen_timestamp = observation.timestamp_seconds


def save_json(result: TrackingResult, path: Path) -> None:
    path.write_text(json.dumps(asdict(result), indent=2) + "\n")

# endregion
