import logging
import re
import time
from pathlib import Path

import cv2

from .device import choose_device, is_mps_failure
from .model import load_model, track_frame
from .models import DEFAULT_MODEL
from .results import add_observation, save_json
from .trajectory import bbox_centroid, iou, mask_centroid
from .types import Detection, ObjectObservation, TrackingResult
from .video import make_writer, open_video, safe_fps, timestamp_seconds
from .visualization import annotate

log = logging.getLogger(__name__)


def select_target(detections: list[Detection], target_id: int | None,
                  previous_box: tuple[float, float, float, float] | None,
                  missed_frames: int = 0) -> Detection | None:
    if not detections:
        return None
    if target_id is not None:
        exact = next((d for d in detections if d.track_id == target_id), None)
        if exact is not None:
            return exact
    if previous_box is None:
        return max(detections, key=lambda d: d.confidence) if target_id is None else None
    # This is local association over a short gap, not appearance re-identification.
    if missed_frames > 2:
        return None
    ranked = sorted(((iou(d.bbox_xyxy, previous_box), d) for d in detections),
                    key=lambda item: item[0], reverse=True)
    best_score, best = ranked[0]
    if best_score < 0.5 or (len(ranked) > 1 and best_score - ranked[1][0] < 0.1):
        return None
    return best


def output_paths(video: Path, query: str, output_dir: Path) -> dict[str, Path]:
    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_") or "object"
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", video.stem).strip("_") or "video"
    base = output_dir / (stem if stem.lower() == slug else f"{stem}_{slug}")
    return {"video": Path(f"{base}_annotated.mp4"),
            "image": Path(f"{base}_last_seen.jpg"),
            "json": Path(f"{base}_tracking.json")}


def _run_once(video: Path, query: str, output_dir: Path, checkpoint: str,
              confidence: float, device: str, show: bool) -> tuple[TrackingResult, dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(video, query, output_dir)
    model = load_model(checkpoint, query)
    capture = open_video(video)
    fps = safe_fps(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = make_writer(paths["video"], fps, (width, height))
    result = TrackingResult(query=query, source_video=str(video.resolve()), fps=fps,
                            device=device, model_checkpoint=checkpoint)
    target_id = None
    previous_box = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = track_frame(model, frame, device, confidence)
            missed_frames = (result.total_frames - result.observations[-1].frame_index - 1
                             if result.observations else 0)
            target = select_target(detections, target_id, previous_box, missed_frames)
            if target is not None:
                if target.track_id is not None and target.track_id != target_id:
                    if target_id is not None:
                        result.id_reassignments += 1
                    target_id = target.track_id
                previous_box = target.bbox_xyxy
                centroid = mask_centroid(target.mask) or bbox_centroid(target.bbox_xyxy)
                observation = ObjectObservation(result.total_frames,
                    timestamp_seconds(result.total_frames, fps), target.track_id,
                    target.confidence, target.bbox_xyxy, centroid)
                add_observation(result, observation)
            annotated = annotate(frame, query, target, result.observations)
            writer.write(annotated)
            if target is not None:
                if not cv2.imwrite(str(paths["image"]), annotated):
                    raise RuntimeError(f"Could not save last-seen image: {paths['image']}")
            if show:
                cv2.imshow("Object tracking (press q to stop)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    result.total_frames += 1
                    break
            result.total_frames += 1
    finally:
        capture.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()
    if not result.observations:
        paths["image"].unlink(missing_ok=True)
    return result, paths


def run_tracking(video: str | Path, query: str, output_dir: str | Path = "data/output",
                 checkpoint: str = DEFAULT_MODEL, confidence: float = 0.25,
                 device: str = "auto", show: bool = False) -> tuple[TrackingResult, dict[str, Path]]:
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty")
    if checkpoint.endswith("-pf.pt"):
        raise ValueError("Prompt-free YOLOE weights do not support text queries; choose a -seg.pt model")
    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1")
    if not Path(video).is_file():
        raise FileNotFoundError(f"Video does not exist: {video}")
    chosen = choose_device(device)
    started = time.perf_counter()
    try:
        result, paths = _run_once(Path(video), query, Path(output_dir), checkpoint, confidence, chosen, show)
    except Exception as exc:
        if chosen != "mps" or not is_mps_failure(exc):
            raise
        log.warning("MPS inference failed (%s); restarting video on CPU", exc)
        result, paths = _run_once(Path(video), query, Path(output_dir), checkpoint, confidence, "cpu", show)
    result.runtime_seconds = time.perf_counter() - started
    save_json(result, paths["json"])
    return result, paths
