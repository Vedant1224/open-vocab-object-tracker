"""Rolling color extraction and ID re-association."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import Detection


@dataclass
class TrackProfile:
    """Rolling appearance state for a canonical track identity."""

    canonical_id: int
    rolling_feature: np.ndarray
    last_seen_frame: int
    last_bbox: tuple[float, float, float, float]
    hits: int = 1


def _l2_normalize(vec: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))

    if norm < 1e-8 or not np.isfinite(norm):
        return None
    return arr / norm


def _foreground_mask(
    crop_shape: tuple[int, int],
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    mask: np.ndarray | None,
    frame_shape: tuple[int, int],
) -> np.ndarray:
    """Return a uint8 mask (0/255) selecting foreground pixels inside the bbox crop."""
    ch, cw = crop_shape

    if mask is not None and np.any(mask):
        full_mask = mask

        if full_mask.shape[:2] != frame_shape:
            full_mask = cv2.resize(
                full_mask.astype(np.uint8),
                (frame_shape[1], frame_shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        crop_mask = (full_mask[y1:y2, x1:x2] > 0).astype(np.uint8) * 255
        if cv2.countNonZero(crop_mask) >= 16:
            return crop_mask

    fg = np.zeros((ch, cw), dtype=np.uint8)
    mx = int(cw * 0.1) if cw >= 10 else 0
    my = int(ch * 0.1) if ch >= 10 else 0

    fg[my : ch - my, mx : cw - mx] = 255
    return fg


def extract_appearance_feature(
    frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    mask: np.ndarray | None = None,
    num_strips: int = 3,
) -> np.ndarray | None:
    """Extract an L2-normalized multi-strip HSV appearance descriptor inside the target mask or bbox."""
    height, width = frame.shape[:2]
    x1 = max(0, min(width, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(height, int(round(bbox_xyxy[1]))))
    x2 = max(0, min(width, int(round(bbox_xyxy[2]))))
    y2 = max(0, min(height, int(round(bbox_xyxy[3]))))

    if x2 - x1 < 4 or y2 - y1 < 4:
        return None

    crop = frame[y1:y2, x1:x2]
    fg_mask = _foreground_mask(crop.shape[:2], x1, y1, x2, y2, mask, (height, width))

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    fg_pixels = gray[fg_mask > 0]

    if fg_pixels.size < 16 or float(np.std(fg_pixels)) < 1.0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch = crop.shape[0]
    strip_dim = 8 * 6 + 8  # 48 HS bins + 8 V bins
    parts: list[np.ndarray] = []

    for idx in range(num_strips):
        sy1 = int(ch * idx / num_strips)
        sy2 = int(ch * (idx + 1) / num_strips)

        if sy2 <= sy1:
            parts.append(np.zeros(strip_dim, dtype=np.float32))
            continue

        sub_hsv = hsv[sy1:sy2]
        sub_mask = fg_mask[sy1:sy2]

        if cv2.countNonZero(sub_mask) < 4:
            parts.append(np.zeros(strip_dim, dtype=np.float32))
            continue

        hs = cv2.calcHist([sub_hsv], [0, 1], sub_mask, [8, 6], [0, 180, 0, 256]).ravel().astype(np.float32)
        v = cv2.calcHist([sub_hsv], [2], sub_mask, [8], [0, 256]).ravel().astype(np.float32)
        
        hs_norm = _l2_normalize(hs)
        v_norm = _l2_normalize(v)
        
        hs_part = hs_norm if hs_norm is not None else np.zeros_like(hs)
        v_part = v_norm if v_norm is not None else np.zeros_like(v)
        
        strip = _l2_normalize(np.concatenate([0.8 * hs_part, 0.2 * v_part]))
        parts.append(strip if strip is not None else np.zeros(strip_dim, dtype=np.float32))

    return _l2_normalize(np.concatenate(parts))


class FeatureStore:
    """Rolling appearance vector store for linking returning BoT-SORT IDs."""

    def __init__(
        self,
        similarity_thresh: float = 0.75,
        ema_alpha: float = 0.90,
        min_update_conf: float = 0.15,
        max_age_frames: int | None = None,
    ) -> None:
        if not 0.0 < similarity_thresh <= 1.0:
            raise ValueError("similarity_thresh must be in (0, 1]")
        if not 0.0 <= ema_alpha < 1.0:
            raise ValueError("ema_alpha must be in [0, 1)")
        
        self.similarity_thresh = similarity_thresh
        self.ema_alpha = ema_alpha
        self.min_update_conf = min_update_conf
        self.max_age_frames = max_age_frames
        self._profiles: dict[int, TrackProfile] = {}
        self._id_map: dict[int, int] = {}

    def has_profile(self, canonical_id: int) -> bool:
        return canonical_id in self._profiles

    def get_profile(self, canonical_id: int) -> TrackProfile | None:
        return self._profiles.get(canonical_id)

    def match_feature(self, feature: np.ndarray | None, canonical_id: int) -> float | None:
        """Return cosine similarity between `feature` and `canonical_id`'s stored rolling vector."""
        profile = self._profiles.get(canonical_id)
        if profile is None or feature is None:
            return None
        
        normed = _l2_normalize(feature)
        if normed is None or normed.shape != profile.rolling_feature.shape:
            return None
        
        return float(np.dot(profile.rolling_feature, normed))

    def _update_profile(self, profile: TrackProfile, det: Detection, frame_index: int) -> None:
        profile.last_seen_frame = frame_index
        profile.last_bbox = det.bbox_xyxy
        profile.hits += 1

        if det.feature is None or det.confidence < self.min_update_conf:
            return
        
        feat = _l2_normalize(det.feature)
        if feat is None or feat.shape != profile.rolling_feature.shape:
            return
        
        # Weight update rate by detection confidence.
        conf_scale = min(1.0, max(0.2, float(det.confidence)))
        eff_alpha = 1.0 - (1.0 - self.ema_alpha) * conf_scale
        blended = _l2_normalize(eff_alpha * profile.rolling_feature + (1.0 - eff_alpha) * feat)
        if blended is not None:
            profile.rolling_feature = blended

    def _next_canonical_id(self, preferred: int) -> int:
        if preferred not in self._profiles:
            return preferred
        return max(self._profiles) + 1

    def resolve(self, detections: list[Detection], frame_index: int) -> list[Detection]:
        """Resolve raw BoT-SORT IDs to canonical IDs and update rolling appearance profiles."""
        if not detections:
            return detections

        active_canonical_ids: set[int] = set()
        unresolved: list[Detection] = []

        # 1. Apply existing raw_id -> canonical_id mappings first.
        for det in detections:
            if det.track_id is None:
                continue

            mapped = self._id_map.get(det.track_id)
            if mapped is not None:
                det.track_id = mapped
                active_canonical_ids.add(mapped)
                profile = self._profiles.get(mapped)

                if profile is not None:
                    self._update_profile(profile, det, frame_index)
            else:
                unresolved.append(det)

        # 2. Match newly seen raw IDs one-to-one against inactive departed profiles.
        inactive_profiles = [
            profile
            for cid, profile in self._profiles.items()
            if cid not in active_canonical_ids
            and profile.last_seen_frame < frame_index
            and (self.max_age_frames is None or frame_index - profile.last_seen_frame <= self.max_age_frames)
        ]

        candidates: list[tuple[float, int, int]] = []
        featurized_indices: list[int] = []

        for idx, det in enumerate(unresolved):
            normed = _l2_normalize(det.feature) if det.feature is not None else None
            if normed is None:
                continue

            det.feature = normed
            featurized_indices.append(idx)

            for p_idx, profile in enumerate(inactive_profiles):
                if normed.shape != profile.rolling_feature.shape:
                    continue

                sim = float(np.dot(normed, profile.rolling_feature))
                if sim >= self.similarity_thresh:
                    candidates.append((sim, idx, p_idx))

        matched_det_indices: set[int] = set()
        matched_profile_indices: set[int] = set()

        for sim, d_idx, p_idx in sorted(candidates, key=lambda item: item[0], reverse=True):
            if d_idx in matched_det_indices or p_idx in matched_profile_indices:
                continue

            det = unresolved[d_idx]
            profile = inactive_profiles[p_idx]
            raw_id = det.track_id

            assert raw_id is not None

            self._id_map[raw_id] = profile.canonical_id
            det.track_id = profile.canonical_id
            active_canonical_ids.add(profile.canonical_id)
            self._update_profile(profile, det, frame_index)
            matched_det_indices.add(d_idx)
            matched_profile_indices.add(p_idx)

        # 3. Register remaining featurized detections as new canonical profiles.
        for idx in featurized_indices:
            if idx in matched_det_indices:
                continue

            det = unresolved[idx]
            raw_id = det.track_id

            assert raw_id is not None
            assert det.feature is not None
            
            cid = self._next_canonical_id(raw_id)
            self._id_map[raw_id] = cid
            det.track_id = cid
            self._profiles[cid] = TrackProfile(
                canonical_id=cid,
                rolling_feature=det.feature.copy(),
                last_seen_frame=frame_index,
                last_bbox=det.bbox_xyxy,
                hits=1,
            )
            active_canonical_ids.add(cid)

        return detections
