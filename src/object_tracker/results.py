import json
from dataclasses import asdict
from pathlib import Path

from .types import ObjectObservation, TrackingResult


def add_observation(result: TrackingResult, observation: ObjectObservation) -> None:
    result.observations.append(observation)
    result.last_seen_frame = observation.frame_index
    result.last_seen_timestamp = observation.timestamp_seconds


def save_json(result: TrackingResult, path: Path) -> None:
    path.write_text(json.dumps(asdict(result), indent=2) + "\n")
