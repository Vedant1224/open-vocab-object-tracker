"""Rolling color extraction and ID re-association."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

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
    created_frame: int = 0
    hits: int = 1
    prototypes: list[np.ndarray] = field(default_factory=list)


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


def extract_spatial_color_feature(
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


def extract_deep_features(
    feature_maps: Sequence | None,
    boxes_xyxy: np.ndarray,
    orig_shape: tuple[int, int],
    masks: Sequence[np.ndarray | None] | None = None,
) -> list[np.ndarray | None]:
    """Pool mean-centered multi-scale detector feature maps over each detection mask or box."""
    if not feature_maps or len(boxes_xyxy) == 0:
        return [None] * len(boxes_xyxy)

    spatial_maps = [fm for fm in feature_maps if getattr(fm, "ndim", 0) == 4]
    if not spatial_maps:
        return [None] * len(boxes_xyxy)

    orig_h, orig_w = orig_shape
    if orig_h <= 0 or orig_w <= 0:
        return [None] * len(boxes_xyxy)

    h_in = int(spatial_maps[0].shape[2]) * 8
    w_in = int(spatial_maps[0].shape[3]) * 8
    gain = min(h_in / float(orig_h), w_in / float(orig_w))
    pad_w = (w_in - orig_w * gain) / 2.0
    pad_h = (h_in - orig_h * gain) / 2.0
    letterbox_matrix = np.array([[gain, 0.0, pad_w], [0.0, gain, pad_h]], dtype=np.float32)

    centered_maps = [fm - fm.mean(dim=(2, 3), keepdim=True) for fm in spatial_maps]
    det_masks = list(masks) if masks is not None else [None] * len(boxes_xyxy)
    results: list[np.ndarray | None] = []

    for box, mask in zip(boxes_xyxy, det_masks):
        bx1 = float(box[0]) * gain + pad_w
        by1 = float(box[1]) * gain + pad_h
        bx2 = float(box[2]) * gain + pad_w
        by2 = float(box[3]) * gain + pad_h
        if bx2 <= bx1 or by2 <= by1:
            results.append(None)
            continue

        lb_mask: np.ndarray | None = None
        if mask is not None and np.any(mask):
            src_mask = mask.astype(np.float32)
            if src_mask.shape[:2] != (orig_h, orig_w):
                src_mask = cv2.resize(src_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            lb_mask = cv2.warpAffine(
                src_mask, letterbox_matrix, (w_in, h_in), flags=cv2.INTER_AREA
            )

        level_vecs: list[np.ndarray] = []
        for fm in centered_maps:
            _, _, fh, fw = fm.shape
            stride = w_in / float(fw)
            fx1 = max(0, min(fw - 1, int(np.floor(bx1 / stride))))
            fy1 = max(0, min(fh - 1, int(np.floor(by1 / stride))))
            fx2 = max(fx1 + 1, min(fw, int(np.ceil(bx2 / stride))))
            fy2 = max(fy1 + 1, min(fh, int(np.ceil(by2 / stride))))

            patch = fm[0, :, fy1:fy2, fx1:fx2]
            pooled_tensor = None
            if lb_mask is not None:
                lvl_mask = cv2.resize(lb_mask, (fw, fh), interpolation=cv2.INTER_AREA)
                w_patch = lvl_mask[fy1:fy2, fx1:fx2]
                w_sum = float(w_patch.sum())
                if w_sum >= 1e-4:
                    weights = fm.new_tensor(w_patch)
                    pooled_tensor = (patch * weights).sum(dim=(1, 2)) / w_sum

            if pooled_tensor is None:
                pooled_tensor = patch.mean(dim=(1, 2))

            pooled = pooled_tensor.detach().cpu().numpy()
            normed = _l2_normalize(pooled)
            level_vecs.append(normed if normed is not None else np.zeros(fm.shape[1], dtype=np.float32))

        results.append(_l2_normalize(np.concatenate(level_vecs)))

    return results


def extract_appearance_feature(
    frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
    mask: np.ndarray | None = None,
    num_strips: int = 3,
    deep_feature: np.ndarray | None = None,
    deep_weight: float = 0.65,
) -> np.ndarray | None:
    """Build an L2-normalized appearance vector from visual crop and optional deep features."""
    color_vec = extract_spatial_color_feature(frame, bbox_xyxy, mask, num_strips=num_strips)
    if color_vec is None:
        return None

    deep_vec = _l2_normalize(deep_feature) if deep_feature is not None else None
    if deep_vec is None:
        return color_vec

    w_deep = float(np.sqrt(max(0.0, min(1.0, deep_weight))))
    w_color = float(np.sqrt(max(0.0, min(1.0, 1.0 - deep_weight))))
    return _l2_normalize(np.concatenate([w_deep * deep_vec, w_color * color_vec]))


class FeatureStore:
    """Rolling appearance vector store for linking returning BoT-SORT IDs."""

    def __init__(
        self,
        similarity_thresh: float = 0.75,
        ema_alpha: float = 0.90,
        min_update_conf: float = 0.15,
        max_age_frames: int | None = None,
        max_prototypes: int = 5,
        prototype_novelty_thresh: float = 0.80,
        min_prototype_conf: float = 0.45,
        relink_window_frames: int = 90,
    ) -> None:
        if not 0.0 < similarity_thresh <= 1.0:
            raise ValueError("similarity_thresh must be in (0, 1]")
        if not 0.0 <= ema_alpha < 1.0:
            raise ValueError("ema_alpha must be in [0, 1)")
        if relink_window_frames < 0:
            raise ValueError("relink_window_frames must be non-negative")
        if max_prototypes < 0:
            raise ValueError("max_prototypes must be non-negative")
        
        self.similarity_thresh = similarity_thresh
        self.ema_alpha = ema_alpha
        self.min_update_conf = min_update_conf
        self.max_age_frames = max_age_frames
        self.max_prototypes = max_prototypes
        self.prototype_novelty_thresh = prototype_novelty_thresh
        self.min_prototype_conf = min_prototype_conf
        self.relink_window_frames = relink_window_frames
        self._profiles: dict[int, TrackProfile] = {}
        self._id_map: dict[int, int] = {}
        self._pending_merges: list[tuple[int, int]] = []

    def has_profile(self, canonical_id: int) -> bool:
        return canonical_id in self._profiles

    def get_profile(self, canonical_id: int) -> TrackProfile | None:
        return self._profiles.get(canonical_id)

    def consume_merges(self) -> list[tuple[int, int]]:
        """Return and clear `(old_canonical_id, new_canonical_id)` merges from recent resolves."""
        merges = list(self._pending_merges)
        self._pending_merges.clear()
        return merges

    def _profile_similarity(self, feature: np.ndarray, profile: TrackProfile) -> float | None:
        if feature.shape != profile.rolling_feature.shape:
            return None
        best = float(np.dot(profile.rolling_feature, feature))
        for proto in profile.prototypes:
            if proto.shape == feature.shape:
                best = max(best, float(np.dot(proto, feature)))
        return best

    def match_feature(self, feature: np.ndarray | None, canonical_id: int) -> float | None:
        """Return cosine similarity between `feature` and `canonical_id`'s stored rolling vector."""
        profile = self._profiles.get(canonical_id)
        if profile is None or feature is None:
            return None
        
        normed = _l2_normalize(feature)
        if normed is None:
            return None
        
        return self._profile_similarity(normed, profile)

    def _maybe_add_prototype(self, profile: TrackProfile, feat: np.ndarray, confidence: float) -> None:
        if self.max_prototypes <= 0 or confidence < self.min_prototype_conf:
            return
        
        if not profile.prototypes:
            profile.prototypes.append(feat.copy())
            return

        best_idx = -1
        best_sim = -1.0
        for idx, proto in enumerate(profile.prototypes):
            if proto.shape == feat.shape:
                sim = float(np.dot(proto, feat))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

        if best_sim >= self.prototype_novelty_thresh and best_idx >= 0:
            if best_idx != len(profile.prototypes) - 1:
                profile.prototypes.append(profile.prototypes.pop(best_idx))
            return

        if len(profile.prototypes) >= self.max_prototypes:
            profile.prototypes.pop(0)
        profile.prototypes.append(feat.copy())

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
        self._maybe_add_prototype(profile, feat, det.confidence)

    def _next_canonical_id(self, preferred: int) -> int:
        if preferred not in self._profiles:
            return preferred
        return max(self._profiles) + 1

    def _is_departed_candidate(
        self, profile: TrackProfile, active_ids: set[int], frame_index: int
    ) -> bool:
        if profile.canonical_id in active_ids or profile.last_seen_frame >= frame_index:
            return False
        if self.max_age_frames is not None and frame_index - profile.last_seen_frame > self.max_age_frames:
            return False
        return True

    def _merge_provisional_tracks(
        self, detections: list[Detection], active_canonical_ids: set[int], frame_index: int
    ) -> None:
        """Merge young tracks that initially appeared partially into matching older departed tracks."""
        if self.relink_window_frames <= 0:
            return
        
        for det in detections:
            if det.track_id is None or det.feature is None or det.confidence < self.min_prototype_conf:
                continue

            cid = det.track_id
            profile = self._profiles.get(cid)
            if profile is None or frame_index - profile.created_frame > self.relink_window_frames:
                continue

            feat = _l2_normalize(det.feature)
            if feat is None:
                continue

            best_sim = self.similarity_thresh
            best_target: TrackProfile | None = None
            for candidate in self._profiles.values():
                if candidate.created_frame >= profile.created_frame:
                    continue
                if not self._is_departed_candidate(candidate, active_canonical_ids, frame_index):
                    continue

                sim = self._profile_similarity(feat, candidate)
                if sim is not None and sim >= best_sim:
                    best_sim = sim
                    best_target = candidate

            if best_target is None:
                continue

            target_cid = best_target.canonical_id
            for raw_id, mapped_cid in list(self._id_map.items()):
                if mapped_cid == cid:
                    self._id_map[raw_id] = target_cid

            for d in detections:
                if d.track_id == cid:
                    d.track_id = target_cid

            best_target.hits += profile.hits
            for proto in profile.prototypes:
                self._maybe_add_prototype(best_target, proto, self.min_prototype_conf)
            
            self._update_profile(best_target, det, frame_index)
            del self._profiles[cid]
            active_canonical_ids.discard(cid)
            active_canonical_ids.add(target_cid)
            self._pending_merges.append((cid, target_cid))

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
            for profile in self._profiles.values()
            if self._is_departed_candidate(profile, active_canonical_ids, frame_index)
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
                sim = self._profile_similarity(normed, profile)
                if sim is not None and sim >= self.similarity_thresh:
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
            new_profile = TrackProfile(
                canonical_id=cid,
                rolling_feature=det.feature.copy(),
                last_seen_frame=frame_index,
                last_bbox=det.bbox_xyxy,
                created_frame=frame_index,
                hits=1,
            )
            self._maybe_add_prototype(new_profile, det.feature, det.confidence)
            self._profiles[cid] = new_profile
            active_canonical_ids.add(cid)

        self._merge_provisional_tracks(detections, active_canonical_ids, frame_index)
        return detections
