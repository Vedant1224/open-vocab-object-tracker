"""Tests for appearance feature extraction and rolling feature-store ID linking."""

from types import SimpleNamespace

import cv2
import numpy as np
import torch

import object_tracker.pipeline as pipeline
from object_tracker.detector import extract_detections
from object_tracker.feature_store import FeatureStore, extract_appearance_feature, extract_deep_features
from object_tracker.types import Detection


def _draw_person_sprite(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                        top_bgr: tuple[int, int, int],
                        bottom_bgr: tuple[int, int, int]) -> None:
    """Draw a textured two-tone sprite so appearance descriptors have distinct HSV structure."""
    mid = y1 + (y2 - y1) // 2
    frame[y1:mid, x1:x2] = top_bgr
    frame[mid:y2, x1:x2] = bottom_bgr
    # Add deterministic texture so grayscale variance is non-zero even in small crops.
    for row in range(y1, y2, 3):
        frame[row : row + 1, x1:x2] = np.clip(
            frame[row : row + 1, x1:x2].astype(np.int16) + 25, 0, 255
        ).astype(np.uint8)


def _make_textured_video(path, frames_data: list[np.ndarray]):
    h, w = frames_data[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (w, h))
    assert writer.isOpened()
    for frame in frames_data:
        writer.write(frame)
    writer.release()
    return path


def test_extract_appearance_feature_rejects_flat_and_tiny_crops():
    black = np.zeros((64, 64, 3), dtype=np.uint8)
    assert extract_appearance_feature(black, (10, 10, 40, 40)) is None
    assert extract_appearance_feature(black, (10, 10, 12, 40)) is None


def test_extract_appearance_feature_separates_distinct_appearances_and_uses_mask():
    frame_a = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_b = np.full((100, 100, 3), 200, dtype=np.uint8)

    _draw_person_sprite(frame_a, 10, 10, 40, 70, (220, 40, 20), (30, 180, 40))
    _draw_person_sprite(frame_b, 55, 20, 85, 80, (220, 40, 20), (30, 180, 40))
    _draw_person_sprite(frame_a, 55, 20, 85, 80, (20, 30, 230), (200, 200, 30))

    mask_a = np.zeros((100, 100), dtype=bool)
    mask_a[10:70, 10:40] = True
    mask_b = np.zeros((100, 100), dtype=bool)
    mask_b[20:80, 55:85] = True

    vec_same_1 = extract_appearance_feature(frame_a, (10, 10, 40, 70), mask=mask_a)
    vec_same_2 = extract_appearance_feature(frame_b, (55, 20, 85, 80), mask=mask_b)
    vec_diff = extract_appearance_feature(frame_a, (55, 20, 85, 80), mask=mask_b)

    assert vec_same_1 is not None and vec_same_2 is not None and vec_diff is not None
    assert np.isclose(np.linalg.norm(vec_same_1), 1.0, atol=1e-5)
    assert float(vec_same_1 @ vec_same_2) > 0.85
    assert float(vec_same_1 @ vec_diff) < 0.50


def test_feature_store_links_reentering_id_and_updates_rolling_vector():
    store = FeatureStore(similarity_thresh=0.75, ema_alpha=0.8)
    feat_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    feat_a_shifted = np.array([0.96, 0.28, 0.0, 0.0], dtype=np.float32)
    feat_b = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    # Frame 0: track 1 enters.
    res0 = store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=feat_a)], frame_index=0)
    assert res0[0].track_id == 1

    # Frame 100: track 1 re-enters after long absence with new BoT-SORT ID 2, alongside new object ID 3.
    res100 = store.resolve([
        Detection((40, 0, 60, 20), 0.85, track_id=2, feature=feat_a_shifted),
        Detection((10, 30, 30, 50), 0.80, track_id=3, feature=feat_b),
    ], frame_index=100)
    assert [d.track_id for d in res100] == [1, 3]

    # Rolling vector stayed unit length and moved slightly toward feat_a_shifted.
    profile = store.get_profile(1)
    assert profile is not None
    assert profile.hits == 2
    assert np.isclose(np.linalg.norm(profile.rolling_feature), 1.0, atol=1e-5)
    assert profile.rolling_feature[1] > 0.0

    # Frame 101: persistent raw_id=2 keeps resolving to canonical_id=1.
    res101 = store.resolve([Detection((42, 0, 62, 20), 0.9, track_id=2, feature=feat_a)], frame_index=101)
    assert res101[0].track_id == 1


def test_feature_store_never_assigns_active_id_twice_in_same_frame():
    store = FeatureStore(similarity_thresh=0.75)
    feat = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=feat)], frame_index=0)
    # Two lookalikes appear simultaneously on frame 1; raw_id=1 keeps 1, raw_id=2 must stay 2.
    res1 = store.resolve([
        Detection((0, 0, 20, 20), 0.9, track_id=1, feature=feat),
        Detection((30, 0, 50, 20), 0.9, track_id=2, feature=feat),
    ], frame_index=1)
    assert [d.track_id for d in res1] == [1, 2]


def test_feature_store_respects_max_age_frames():
    store = FeatureStore(similarity_thresh=0.75, max_age_frames=10)
    feat = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=feat)], frame_index=0)
    res15 = store.resolve([Detection((30, 0, 50, 20), 0.9, track_id=2, feature=feat)], frame_index=15)
    assert res15[0].track_id == 2


def test_pipeline_single_target_relinks_returning_id_and_ignores_bystander(tmp_path, monkeypatch):
    frames = []
    for idx in range(6):
        f = np.full((96, 128, 3), 20, dtype=np.uint8)
        if idx in (0, 1):
            _draw_person_sprite(f, 10, 16, 34, 76, (220, 40, 20), (30, 180, 40))
        if idx in (2, 3, 4):
            # Bystander with completely different colors walks through while target is absent.
            _draw_person_sprite(f, 50, 16, 74, 76, (20, 30, 230), (220, 220, 30))
        if idx == 5:
            # Original target re-enters on the right side with a brand-new BoT-SORT ID (3).
            _draw_person_sprite(f, 90, 16, 114, 76, (220, 40, 20), (30, 180, 40))
        frames.append(f)

    video = _make_textured_video(tmp_path / "reenter_single.mp4", frames)
    stub_dets = iter([
        [Detection((10, 16, 34, 76), 0.9, 1)],
        [Detection((10, 16, 34, 76), 0.9, 1)],
        [Detection((50, 16, 74, 76), 0.92, 2)],
        [Detection((50, 16, 74, 76), 0.92, 2)],
        [Detection((50, 16, 74, 76), 0.92, 2)],
        [Detection((90, 16, 114, 76), 0.85, 3)],
    ])
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: next(stub_dets))

    result, _ = pipeline.run_tracking(
        video, "person", tmp_path / "out", detect_interval=1, reid=True
    )

    assert [o.frame_index for o in result.observations] == [0, 1, 5]
    assert [o.track_id for o in result.observations] == [1, 1, 1]
    assert result.id_reassignments == 0
    assert result.last_seen_frame == 5


def test_pipeline_track_all_relinks_returning_id(tmp_path, monkeypatch):
    frames = []
    for idx in range(5):
        f = np.full((96, 128, 3), 20, dtype=np.uint8)
        if idx in (0, 1):
            _draw_person_sprite(f, 10, 16, 34, 76, (220, 40, 20), (30, 180, 40))
        if idx in (1, 2, 3):
            _draw_person_sprite(f, 50, 16, 74, 76, (20, 30, 230), (220, 220, 30))
        if idx == 4:
            _draw_person_sprite(f, 90, 16, 114, 76, (220, 40, 20), (30, 180, 40))
        frames.append(f)

    video = _make_textured_video(tmp_path / "reenter_all.mp4", frames)
    stub_dets = iter([
        [Detection((10, 16, 34, 76), 0.9, 1)],
        [Detection((10, 16, 34, 76), 0.9, 1), Detection((50, 16, 74, 76), 0.88, 2)],
        [Detection((50, 16, 74, 76), 0.88, 2)],
        [Detection((50, 16, 74, 76), 0.88, 2)],
        [Detection((90, 16, 114, 76), 0.85, 3)],
    ])
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: next(stub_dets))

    result, _ = pipeline.run_tracking(
        video, "person", tmp_path / "out", track_all=True, reid=True
    )

    assert sorted(result.tracks) == ["1", "2"]
    assert [o.frame_index for o in result.tracks["1"]] == [0, 1, 4]
    assert [o.frame_index for o in result.tracks["2"]] == [1, 2, 3]


def test_feature_store_retains_diverse_entry_prototype_after_ema_shifts():
    store = FeatureStore(similarity_thresh=0.75, ema_alpha=0.5, prototype_novelty_thresh=0.80)
    entry_feat = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    standing_feat = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=entry_feat)], frame_index=0)
    # Shift EMA strongly toward standing_feat over several frames.
    for f_idx in range(1, 15):
        store.resolve([Detection((10, 0, 30, 20), 0.9, track_id=1, feature=standing_feat)], frame_index=f_idx)

    # Returning with the original entry_feat should still match via the retained entry prototype.
    res = store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=2, feature=entry_feat)], frame_index=100)
    assert res[0].track_id == 1


def test_pipeline_track_all_merges_provisional_track_after_partial_entry(tmp_path, monkeypatch):
    frames = []
    for idx in range(5):
        f = np.full((96, 128, 3), 20, dtype=np.uint8)
        if idx == 0:
            _draw_person_sprite(f, 10, 16, 34, 76, (220, 40, 20), (30, 180, 40))
        if idx == 3:
            # Partial / occluded entry with temporarily different appearance.
            _draw_person_sprite(f, 90, 56, 114, 92, (20, 30, 230), (20, 30, 230))
        if idx == 4:
            # Steps fully into view matching original target.
            _draw_person_sprite(f, 90, 16, 114, 76, (220, 40, 20), (30, 180, 40))
        frames.append(f)

    video = _make_textured_video(tmp_path / "provisional.mp4", frames)
    stub_dets = iter([
        [Detection((10, 16, 34, 76), 0.9, 1)],
        [],
        [],
        [Detection((90, 56, 114, 92), 0.6, 2)],
        [Detection((90, 16, 114, 76), 0.9, 2)],
    ])
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: next(stub_dets))

    result, _ = pipeline.run_tracking(
        video, "person", tmp_path / "out", track_all=True, reid=True
    )

    assert list(result.tracks) == ["1"]
    assert [o.frame_index for o in result.tracks["1"]] == [0, 3, 4]
    assert all(o.track_id == 1 for o in result.tracks["1"])


def test_pipeline_relink_window_scales_with_fps(tmp_path, monkeypatch):
    captured_windows = []
    orig_cls = pipeline.FeatureStore

    def spy_store(*args, **kwargs):
        store = orig_cls(*args, **kwargs)
        captured_windows.append(store.relink_window_frames)
        return store

    monkeypatch.setattr(pipeline, "FeatureStore", spy_store)
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: [])

    # make_video writes at 6 FPS; 3.0 s * 6 FPS = 18 frames (rather than hardcoded 90).
    video = _make_textured_video(tmp_path / "fps6.mp4", [np.zeros((64, 64, 3), dtype=np.uint8)])
    pipeline.run_tracking(video, "person", tmp_path / "out", track_all=True, reid=True)
    assert captured_windows == [18]


def test_feature_store_lru_prototype_eviction_keeps_recently_matched_view():
    store = FeatureStore(
        similarity_thresh=0.75,
        ema_alpha=0.9,
        max_prototypes=2,
        prototype_novelty_thresh=0.80,
    )
    view_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    view_glitch = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    view_c = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    # Frame 0 adds view_a; frame 1 adds one-off view_glitch (cache: [view_a, view_glitch]).
    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=view_a)], frame_index=0)
    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=view_glitch)], frame_index=1)

    # Frame 2 matches view_a again, promoting it to MRU (cache: [view_glitch, view_a]).
    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=view_a)], frame_index=2)

    # Frame 3 adds novel view_c; LRU evicts view_glitch instead of view_a.
    store.resolve([Detection((0, 0, 20, 20), 0.9, track_id=1, feature=view_c)], frame_index=3)

    profile = store.get_profile(1)
    assert profile is not None
    assert len(profile.prototypes) == 2
    assert np.allclose(profile.prototypes[0], view_a)
    assert np.allclose(profile.prototypes[1], view_c)


def test_extract_deep_features_ignores_3d_text_feats_and_mean_centers():
    # Two synthetic spatial maps (P3 stride 8, P4 stride 16) plus a 3D txt_feats tensor.
    p3 = torch.full((1, 8, 8, 8), 10.0)
    p3[0, :4, 1:3, 1:3] += 5.0   # box A signature
    p3[0, 4:, 5:7, 5:7] += 5.0   # box B signature
    p4 = torch.full((1, 16, 4, 4), 10.0)
    p4[0, :8, 0:2, 0:2] += 5.0
    p4[0, 8:, 2:4, 2:4] += 5.0
    txt_feats = torch.ones((1, 1, 16))

    boxes = np.array([[8.0, 8.0, 24.0, 24.0], [40.0, 40.0, 56.0, 56.0]], dtype=np.float32)
    vecs = extract_deep_features([p3, p4, txt_feats], boxes, (64, 64))

    assert len(vecs) == 2
    assert vecs[0] is not None and vecs[1] is not None
    assert vecs[0].shape == (24,)
    assert np.isclose(np.linalg.norm(vecs[0]), 1.0, atol=1e-5)
    assert float(vecs[0] @ vecs[1]) < 0.2


def test_hybrid_feature_survives_color_shift_when_deep_matches():
    frame_a = np.full((96, 96, 3), 20, dtype=np.uint8)
    _draw_person_sprite(frame_a, 20, 16, 60, 80, (220, 40, 20), (30, 180, 40))
    # Simulate strong shadow/cool tint shift while keeping deep representation aligned.
    hsv = cv2.cvtColor(frame_a, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.45, 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * 0.45, 0, 255)
    frame_b = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    deep = np.array([1.0, 0.5, -0.5, 0.25], dtype=np.float32)
    color_only_a = extract_appearance_feature(frame_a, (20, 16, 60, 80))
    color_only_b = extract_appearance_feature(frame_b, (20, 16, 60, 80))
    hybrid_a = extract_appearance_feature(frame_a, (20, 16, 60, 80), deep_feature=deep, deep_weight=0.65)
    hybrid_b = extract_appearance_feature(frame_b, (20, 16, 60, 80), deep_feature=deep, deep_weight=0.65)

    assert color_only_a is not None and color_only_b is not None
    assert hybrid_a is not None and hybrid_b is not None
    assert float(hybrid_a @ hybrid_b) > float(color_only_a @ color_only_b)
    assert float(hybrid_a @ hybrid_b) >= 0.64


def test_extract_detections_populates_hybrid_feature_when_frame_given():
    class TensorLike:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

        def int(self):
            return TensorLike(self._arr.astype(int))

        def tolist(self):
            return self._arr.tolist()

    class Boxes:
        xyxy = TensorLike([[16, 16, 48, 64]])
        conf = TensorLike([0.9])
        id = TensorLike([4])

        def __len__(self):
            return 1

    frame = np.full((80, 80, 3), 20, dtype=np.uint8)
    _draw_person_sprite(frame, 16, 16, 48, 64, (220, 40, 20), (30, 180, 40))
    fm = torch.randn((1, 8, 10, 10))
    res = SimpleNamespace(boxes=Boxes(), masks=None)

    dets = extract_detections(res, (80, 80), frame=frame, feature_maps=[fm])
    assert len(dets) == 1
    assert dets[0].feature is not None
    assert dets[0].feature.shape == (8 + 168,)
    assert np.isclose(np.linalg.norm(dets[0].feature), 1.0, atol=1e-5)


def test_extract_deep_features_uses_mask_to_ignore_box_corner_background():
    # 16x16 feature map (128x128 image), box [32, 32, 96, 96] -> [4:12, 4:12],
    # foreground mask [48, 48, 80, 80] -> [6:10, 6:10].
    fm_a = torch.zeros((1, 8, 16, 16))
    fm_b = torch.zeros((1, 8, 16, 16))
    fg_sig = torch.tensor([1.0, 2.0, -1.0, 0.5, 0.0, 1.0, -0.5, 0.2]).view(8, 1, 1)
    fm_a[0, :, 6:10, 6:10] = fg_sig
    fm_b[0, :, 6:10, 6:10] = fg_sig

    # Zero-mean background clutter inside the box corners (balanced outside the box).
    bg_a = torch.tensor([15.0, -15.0, 0.0, 0.0, 15.0, -15.0, 0.0, 0.0]).view(8, 1, 1)
    bg_b = torch.tensor([0.0, 0.0, -15.0, 15.0, 0.0, 0.0, -15.0, 15.0]).view(8, 1, 1)
    fm_a[0, :, 4:6, 4:6] = bg_a
    fm_a[0, :, 0:2, 0:2] = -bg_a
    fm_b[0, :, 10:12, 10:12] = bg_b
    fm_b[0, :, 14:16, 14:16] = -bg_b

    mask = np.zeros((128, 128), dtype=bool)
    mask[48:80, 48:80] = True
    box = np.array([[32.0, 32.0, 96.0, 96.0]], dtype=np.float32)

    unmasked_a = extract_deep_features([fm_a], box, (128, 128))[0]
    unmasked_b = extract_deep_features([fm_b], box, (128, 128))[0]
    masked_a = extract_deep_features([fm_a], box, (128, 128), masks=[mask])[0]
    masked_b = extract_deep_features([fm_b], box, (128, 128), masks=[mask])[0]

    assert unmasked_a is not None and unmasked_b is not None
    assert masked_a is not None and masked_b is not None
    assert float(masked_a @ masked_b) > 0.99
    assert float(masked_a @ masked_b) > float(unmasked_a @ unmasked_b)





