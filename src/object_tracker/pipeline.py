"""Main video processing pipeline for open-vocabulary object tracking."""

import logging
import re
import time
from pathlib import Path

import cv2
import numpy as np

from .detector import DEFAULT_MODEL, load_model, track_frame
from .feature_store import FeatureStore, extract_appearance_feature
from .tracker import (
    extract_feature_points,
    select_target,
    track_optical_flow,
    translate_bbox,
    translate_mask,
)
from .trajectory import bbox_centroid, mask_centroid
from .types import Detection, ObjectObservation, TrackingResult
from .utils import (
    add_observation,
    choose_device,
    compute_scaled_dimensions,
    is_mps_failure,
    make_writer,
    open_video,
    safe_fps,
    save_json,
    timestamp_seconds,
)
from .visualization import annotate, annotate_many

log = logging.getLogger(__name__)

DEFAULT_DETECT_INTERVAL = 3
DEFAULT_MAX_FPS = 30.0
DEFAULT_MAX_RES = 720
DEFAULT_RELINK_WINDOW_SECONDS = 3.0


def output_paths(video: Path, query: str, output_dir: Path, track_all: bool = False) -> dict[str, Path]:
    slug = re.sub(r"[^a-z0-9]+", "_", query.lower()).strip("_") or "object"
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", video.stem).strip("_") or "video"
    base = output_dir / (stem if stem.lower() == slug else f"{stem}_{slug}")
    if track_all:
        base = Path(f"{base}_all")

    return {
        "video": Path(f"{base}_annotated.mp4"),
        "image": Path(f"{base}_last_seen.jpg"),
        "json": Path(f"{base}_tracking.json"),
    }


def _apply_track_merges(
    result: TrackingResult,
    merges: list[tuple[int, int]],
) -> None:
    for old_id, new_id in merges:
        if result.mode == "all":
            absorbed = result.tracks.pop(str(old_id), [])
            if absorbed:
                for obs in absorbed:
                    obs.track_id = new_id
                
                target_list = result.tracks.setdefault(str(new_id), [])
                target_list.extend(absorbed)
                target_list.sort(key=lambda obs: obs.frame_index)
        else:
            for obs in result.observations:
                if obs.track_id == old_id:
                    obs.track_id = new_id
            
            prev_id: int | None = None
            reassignments = 0
            for obs in result.observations:
                if obs.track_id is not None:
                    if prev_id is not None and obs.track_id != prev_id:
                        reassignments += 1
                    
                    prev_id = obs.track_id
            
            result.id_reassignments = reassignments


def _detect_and_resolve(
    model,
    frame: np.ndarray,
    device: str,
    confidence: float,
    feature_store: FeatureStore | None,
    frame_index: int,
) -> tuple[list[Detection], list[tuple[int, int]]]:
    detections = track_frame(model, frame, device, confidence)
    merges: list[tuple[int, int]] = []
    
    if feature_store is not None:
        for det in detections:
            if det.feature is None:
                det.feature = extract_appearance_feature(frame, det.bbox_xyxy, det.mask)
        
        detections = feature_store.resolve(detections, frame_index)
        merges = feature_store.consume_merges()
    
    return detections, merges


def run_tracking(video: str | Path, query: str, output_dir: str | Path = "data/output",
                 checkpoint: str = DEFAULT_MODEL,
                 device: str = "auto", show: bool = False,
                 max_fps: float | None = DEFAULT_MAX_FPS, max_res: int | None = DEFAULT_MAX_RES,
                 acquire_confidence: float = 0.25, maintain_confidence: float | None = 0.10,
                 detect_interval: int = DEFAULT_DETECT_INTERVAL,
                 ensemble: bool = True, track_all: bool = False,
                 reid: bool = True, reid_threshold: float = 0.75) -> tuple[TrackingResult, dict[str, Path]]:
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty")

    if checkpoint.endswith("-pf.pt"):
        raise ValueError("Prompt-free YOLOE weights do not support text queries; choose a -seg.pt model")

    if not 0 < acquire_confidence < 1:
        raise ValueError("Acquire confidence must be between 0 and 1")

    if maintain_confidence is not None and not 0 < maintain_confidence < 1:
        raise ValueError("Maintain confidence must be between 0 and 1")

    if detect_interval < 1:
        raise ValueError("Detection interval must be at least 1")

    if not 0 < reid_threshold <= 1:
        raise ValueError("ReID threshold must be between 0 and 1")

    if not Path(video).is_file():
        raise FileNotFoundError(f"Video does not exist: {video}")

    chosen = choose_device(device)
    started = time.perf_counter()
    try:
        result, paths = _run_once(Path(video), query, Path(output_dir), checkpoint, chosen, show,
                                  max_fps, max_res, acquire_confidence, maintain_confidence, detect_interval,
                                  ensemble, track_all, reid, reid_threshold)
    except Exception as exc:
        if chosen != "mps" or not is_mps_failure(exc):
            raise

        log.warning("MPS inference failed (%s); restarting video on CPU", exc)
        result, paths = _run_once(Path(video), query, Path(output_dir), checkpoint, "cpu", show,
                                  max_fps, max_res, acquire_confidence, maintain_confidence, detect_interval,
                                  ensemble, track_all, reid, reid_threshold)

    result.runtime_seconds = time.perf_counter() - started
    save_json(result, paths["json"])
    return result, paths


def _run_once(video: Path, query: str, output_dir: Path,
              checkpoint: str,
              device: str, show: bool,
              max_fps: float | None = None, max_res: int | None = None,
              acquire_confidence: float = 0.25, maintain_confidence: float | None = 0.10,
              detect_interval: int = 1,
              ensemble: bool = True, track_all: bool = False,
              reid: bool = True, reid_threshold: float = 0.75) -> tuple[TrackingResult, dict[str, Path]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(video, query, output_dir, track_all)
    model = load_model(checkpoint, query, ensemble)
    capture = open_video(video)

    raw_fps = safe_fps(capture.get(cv2.CAP_PROP_FPS))
    raw_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_fps = safe_fps(min(raw_fps, float(max_fps))) if max_fps and max_fps > 0 else raw_fps
    target_width, target_height = compute_scaled_dimensions(raw_width, raw_height, max_res)
    writer = make_writer(paths["video"], output_fps, (target_width, target_height))

    result = TrackingResult(query=query, source_video=str(video.resolve()), fps=output_fps,
                            device=device, model_checkpoint=checkpoint,
                            ensemble=ensemble, mode="all" if track_all else "single")
    
    target_id = None
    last_confirmed_id = None
    previous_box = None
    last_target: Detection | None = None
    prev_gray: np.ndarray | None = None
    track_points: np.ndarray | None = None
    cum_dx: float = 0.0
    cum_dy: float = 0.0
    last_seen_annotated: np.ndarray | None = None
    missed_detections = 0
    relink_window_frames = max(1, int(round(DEFAULT_RELINK_WINDOW_SECONDS * output_fps)))
    feature_store = (
        FeatureStore(similarity_thresh=reid_threshold, relink_window_frames=relink_window_frames)
        if reid
        else None
    )

    raw_frame_idx = 0
    next_sample_frame = 0.0
    frame_step = raw_fps / output_fps if output_fps > 0 else 1.0
    stride = 1 if track_all else int(detect_interval)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if raw_frame_idx + 1e-4 < next_sample_frame:
                raw_frame_idx += 1
                continue

            next_sample_frame += frame_step
            raw_frame_idx += 1

            if (frame.shape[1], frame.shape[0]) != (target_width, target_height):
                frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)

            curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            should_detect = (stride <= 1) or (result.total_frames % stride == 0)

            confirmed = False
            target: Detection | None = None
            annotated = frame
            if track_all:
                detections, merges = _detect_and_resolve(
                    model, frame, device, acquire_confidence, feature_store, result.total_frames
                )
                if merges:
                    _apply_track_merges(result, merges)
                tracked = [d for d in detections if d.track_id is not None and d.confidence >= acquire_confidence]
                for detection in tracked:
                    observation = ObjectObservation(
                        result.total_frames, timestamp_seconds(result.total_frames, output_fps),
                        detection.track_id, detection.confidence, detection.bbox_xyxy,
                        mask_centroid(detection.mask) or bbox_centroid(detection.bbox_xyxy),
                    )
                    result.tracks.setdefault(str(detection.track_id), []).append(observation)
                    result.last_seen_frame = observation.frame_index
                    result.last_seen_timestamp = observation.timestamp_seconds
                annotated = annotate_many(frame, query, tracked, result.tracks)
                confirmed = bool(tracked)
            elif should_detect:
                detect_conf = min(acquire_confidence, maintain_confidence) if maintain_confidence is not None else acquire_confidence
                detections, merges = _detect_and_resolve(
                    model, frame, device, detect_conf, feature_store, result.total_frames
                )
                if merges:
                    _apply_track_merges(result, merges)
                    for old_id, new_id in merges:
                        if target_id == old_id:
                            target_id = new_id
                        if last_confirmed_id == old_id:
                            last_confirmed_id = new_id
                missed_frames = (result.total_frames - result.last_seen_frame - 1
                                 if result.last_seen_frame is not None else 0)
                locked_profile = (
                    feature_store.get_profile(last_confirmed_id)
                    if feature_store is not None and last_confirmed_id is not None
                    else None
                )
                allow_reacquire = locked_profile is None or locked_profile.hits < 2

                target = select_target(detections, target_id, previous_box, missed_frames,
                                       acquire_confidence=acquire_confidence,
                                       max_gap_frames=max(2, 2 * stride),
                                       preferred_id=last_confirmed_id,
                                       allow_reacquire=allow_reacquire)
                if target is not None:
                    confirmed = True
                    missed_detections = 0
                    if target.track_id is not None:
                        if last_confirmed_id is not None and target.track_id != last_confirmed_id:
                            result.id_reassignments += 1
                        last_confirmed_id = target.track_id
                        target_id = target.track_id

                    previous_box = target.bbox_xyxy
                    last_target = target
                    cum_dx = 0.0
                    cum_dy = 0.0
                    track_points = extract_feature_points(curr_gray, target.bbox_xyxy, target.mask)

                    centroid = mask_centroid(target.mask) or bbox_centroid(target.bbox_xyxy)
                    observation = ObjectObservation(
                        result.total_frames,
                        timestamp_seconds(result.total_frames, output_fps),
                        target.track_id,
                        target.confidence,
                        target.bbox_xyxy,
                        centroid,
                    )
                    add_observation(result, observation)
                else:
                    missed_detections += 1
                    if missed_detections >= 2:
                        last_target = None
                        track_points = None
                        target_id = None
                        previous_box = None
            else:
                if last_target is not None and prev_gray is not None and track_points is not None:
                    dx, dy, next_points = track_optical_flow(prev_gray, curr_gray, track_points)
                    if next_points is None:
                        track_points = None
                        target = None
                    else:
                        track_points = next_points
                        cum_dx += dx
                        cum_dy += dy

                        pred_box = translate_bbox(last_target.bbox_xyxy, cum_dx, cum_dy, (target_height, target_width))
                        pred_mask = translate_mask(last_target.mask, cum_dx, cum_dy, (target_height, target_width))
                        pred_centroid = mask_centroid(pred_mask) or bbox_centroid(pred_box)

                        target = Detection(
                            bbox_xyxy=pred_box,
                            confidence=last_target.confidence,
                            track_id=target_id,
                            mask=pred_mask,
                            source="optical_flow",
                        )
                        previous_box = pred_box

                        observation = ObjectObservation(
                            result.total_frames,
                            timestamp_seconds(result.total_frames, output_fps),
                            target.track_id,
                            target.confidence,
                            target.bbox_xyxy,
                            pred_centroid,
                            source="optical_flow",
                        )
                        add_observation(result, observation)
                else:
                    target = None

            prev_gray = curr_gray

            if not track_all:
                annotated = annotate(frame, query, target, result.observations)
            writer.write(annotated)
            if confirmed:
                last_seen_annotated = annotated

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

    if last_seen_annotated is not None:
        if not cv2.imwrite(str(paths["image"]), last_seen_annotated):
            raise RuntimeError(f"Could not save last-seen image: {paths['image']}")
    else:
        paths["image"].unlink(missing_ok=True)

    return result, paths
