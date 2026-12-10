from dataclasses import dataclass, field

import numpy as np


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None
    mask: np.ndarray | None = None
    source: str = "detector"
    feature: np.ndarray | None = None


@dataclass
class ObjectObservation:
    frame_index: int
    timestamp_seconds: float
    track_id: int | None
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    centroid: tuple[float, float]
    visible: bool = True
    source: str = "detector"


@dataclass
class TrackingResult:
    query: str
    source_video: str
    fps: float
    total_frames: int = 0
    observations: list[ObjectObservation] = field(default_factory=list)
    last_seen_frame: int | None = None
    last_seen_timestamp: float | None = None
    runtime_seconds: float = 0.0
    device: str = "cpu"
    id_reassignments: int = 0
    model_checkpoint: str = ""
    ensemble: bool = True
    mode: str = "single"
    tracks: dict[str, list[ObjectObservation]] = field(default_factory=dict)

    @property
    def frames_observed(self) -> int:
        if self.mode == "all":
            return len({o.frame_index for track in self.tracks.values() for o in track})
        return len(self.observations)

    @property
    def frames_confirmed(self) -> int:
        if self.mode == "all":
            return self.frames_observed
        return sum(o.source == "detector" for o in self.observations)

    @property
    def frames_estimated(self) -> int:
        return sum(o.source == "optical_flow" for o in self.observations)
