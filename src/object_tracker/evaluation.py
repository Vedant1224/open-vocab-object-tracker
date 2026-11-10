"""Small, model-independent summaries for prompt comparisons."""

import csv
import json
from pathlib import Path
from statistics import fmean

from .types import TrackingResult


def longest_missing_run(result: TrackingResult) -> int:
    if result.total_frames == 0:
        return 0
    observed = sorted({o.frame_index for o in result.observations})
    boundaries = [-1, *observed, result.total_frames]
    return max(end - start - 1 for start, end in zip(boundaries, boundaries[1:]))


def summarize(result: TrackingResult) -> dict:
    observed = result.frames_observed
    confirmed = [o for o in result.observations if o.source == "detector"]
    return {
        "query": result.query,
        "total_frames": result.total_frames,
        "observed_frames": observed,
        "confirmed_frames": result.frames_confirmed,
        "estimated_frames": result.frames_estimated,
        "coverage_percent": round(100 * observed / result.total_frames, 2)
        if result.total_frames else 0.0,
        "mean_confidence": round(fmean(o.confidence for o in confirmed), 3)
        if confirmed else None,
        "last_seen_frame": result.last_seen_frame,
        "last_seen_seconds": result.last_seen_timestamp,
        "longest_missing_run": longest_missing_run(result),
        "track_ids": sorted({o.track_id for o in result.observations if o.track_id is not None}),
        "id_reassignments": result.id_reassignments,
        "runtime_seconds": round(result.runtime_seconds, 2),
        "device": result.device,
    }


def save_comparison(rows: list[dict], csv_path: Path, json_path: Path,
                    source_video: str, model: str, confidence: float) -> None:
    if not rows:
        raise ValueError("At least one query is required")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "track_ids": ",".join(map(str, row["track_ids"]))})
    json_path.write_text(json.dumps({"source_video": source_video, "model": model,
                                     "confidence": confidence, "queries": rows}, indent=2) + "\n")
