import json

import cv2
import numpy as np

import object_tracker.pipeline as pipeline

from object_tracker.detector import DEFAULT_MODEL, MODEL_OPTIONS
from object_tracker.pipeline import output_paths, run_tracking
from object_tracker.tracker import select_target
from object_tracker.types import Detection, ObjectObservation, TrackingResult
from object_tracker.utils import add_observation, save_json


class ArrayTensor:
    """Minimal tensor interface for testing prompt averaging without model imports."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    @property
    def shape(self):
        return self.values.shape

    def mean(self, dim, keepdim):
        return ArrayTensor(self.values.mean(axis=dim, keepdims=keepdim))

    def norm(self, dim, keepdim):
        return ArrayTensor(np.linalg.norm(self.values, axis=dim, keepdims=keepdim))

    def __truediv__(self, other):
        return ArrayTensor(self.values / other.values)


def test_target_selection():
    low = Detection((0, 0, 10, 10), 0.4, 1)
    high = Detection((20, 20, 30, 30), 0.9, 2)
    assert select_target([low, high], None, None) is high
    assert select_target([low, high], 1, high.bbox_xyxy) is low
    assert select_target([high], 1, low.bbox_xyxy) is None
    assert select_target([], None, None) is None
    assert select_target([low, high], None, (1, 1, 9, 9)) is low
    assert select_target([high], None, (1, 1, 9, 9)) is None


def test_short_gap_id_recovery_is_conservative():
    previous = (10, 10, 30, 30)
    shifted = Detection((12, 10, 32, 30), 0.6, 9)
    distant = Detection((50, 50, 70, 70), 0.9, 10)
    assert select_target([shifted, distant], 3, previous, missed_frames=1) is shifted
    assert select_target([shifted], 3, previous, missed_frames=3) is None
    assert select_target([distant], 3, previous, missed_frames=0) is None
    near_tie = Detection((11, 11, 31, 31), 0.8, 11)
    assert select_target([shifted, near_tie], 3, previous, missed_frames=1) is None
    original_id = Detection((60, 60, 80, 80), 0.4, 3)
    assert select_target([shifted, original_id], 3, previous, missed_frames=10) is original_id


def test_last_seen_and_empty_json(tmp_path):
    result = TrackingResult("person", "test.mp4", 30)
    path = tmp_path / "tracking.json"
    save_json(result, path)
    assert json.loads(path.read_text())["last_seen_frame"] is None
    assert json.loads(path.read_text())["observations"] == []
    first = ObjectObservation(1, 1 / 30, 3, .8, (0, 0, 10, 10), (5, 5))
    last = ObjectObservation(4, 4 / 30, 3, .7, (1, 1, 11, 11), (6, 6))
    add_observation(result, first)
    add_observation(result, last)
    save_json(result, path)
    data = json.loads(path.read_text())
    assert data["last_seen_frame"] == 4
    assert data["observations"][1]["bbox_xyxy"] == [1, 1, 11, 11]
    assert result.frames_observed == 2


def test_output_names(tmp_path):
    paths = output_paths(tmp_path / "worksite.mp4", "person", tmp_path)
    assert paths["video"].name == "worksite_person_annotated.mp4"


def test_mps_failure_restarts_on_cpu(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()
    devices = []

    def fake_run(*args):
        device = args[4]
        devices.append(device)
        if device == "mps":
            raise RuntimeError("MPS operation unsupported")
        return TrackingResult("person", str(source), 30, device="cpu"), {
            "json": tmp_path / "result.json"}

    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "mps")
    monkeypatch.setattr(pipeline, "_run_once", fake_run)
    result, paths = pipeline.run_tracking(source, "person")
    assert devices == ["mps", "cpu"]
    assert result.device == "cpu"
    assert json.loads(paths["json"].read_text())["device"] == "cpu"


def test_default_model_is_selectable_and_used(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()
    checkpoints = []

    def fake_run(video, query, output_dir, checkpoint, device, show, *args, **kwargs):
        checkpoints.append(checkpoint)
        return TrackingResult(query, str(video), 30, device=device), {
            "json": tmp_path / "result.json"}

    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "_run_once", fake_run)
    pipeline.run_tracking(source, "person")
    pipeline.run_tracking(source, "person", checkpoint="yoloe-26m-seg.pt")
    assert DEFAULT_MODEL in MODEL_OPTIONS
    assert checkpoints == [DEFAULT_MODEL, "yoloe-26m-seg.pt"]


def test_pipeline_rebinds_only_to_observed_short_gap_detection(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 5, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    observations = iter([
        [Detection((10, 10, 30, 30), .8, 1)],
        [],
        [Detection((11, 10, 31, 30), .7, 2)],
    ])
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: next(observations))
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    result, paths = pipeline.run_tracking(video, "person", output_dir=tmp_path / "out",
                                          detect_interval=1)
    assert [o.frame_index for o in result.observations] == [0, 2]
    assert [o.track_id for o in result.observations] == [1, 2]
    assert result.id_reassignments == 1
    assert json.loads(paths["json"].read_text())["id_reassignments"] == 1
    assert json.loads(paths["json"].read_text())["model_checkpoint"] == DEFAULT_MODEL


def test_package_main_invokes_cli(monkeypatch):
    import object_tracker.__main__ as pkg_main

    called = False

    def fake_main():
        nonlocal called
        called = True

    monkeypatch.setattr(pkg_main, "main", fake_main)
    pkg_main.main()
    assert called


def test_optical_flow_tracking():
    from object_tracker.tracker import extract_feature_points, track_optical_flow, translate_bbox

    # Create synthetic frame with high-contrast corner (square at 20, 20)
    img1 = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(img1, (20, 20), (40, 40), 255, -1)

    pts = extract_feature_points(img1, (15.0, 15.0, 45.0, 45.0))
    assert pts is not None and len(pts) > 0

    # Shift image by +5 in x, +3 in y
    img2 = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(img2, (25, 23), (45, 43), 255, -1)

    dx, dy, next_pts = track_optical_flow(img1, img2, pts)
    assert abs(dx - 5.0) < 0.5
    assert abs(dy - 3.0) < 0.5

    box = translate_bbox((15.0, 15.0, 45.0, 45.0), dx, dy, (100, 100))
    assert abs(box[0] - 20.0) < 0.5 and abs(box[1] - 18.0) < 0.5


def test_optical_flow_fast_motion():
    from object_tracker.tracker import extract_feature_points, track_optical_flow

    # Fast motion of 18 pixels (typical human stride across frames)
    img1 = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(img1, (60, 40), (90, 70), 255, -1)

    pts = extract_feature_points(img1, (55.0, 35.0, 95.0, 75.0))
    assert pts is not None and len(pts) > 0

    img2 = np.zeros((120, 120), dtype=np.uint8)
    cv2.rectangle(img2, (42, 42), (72, 72), 255, -1)

    dx, dy, _ = track_optical_flow(img1, img2, pts)
    assert abs(dx - (-18.0)) < 1.0
    assert abs(dy - 2.0) < 1.0


def test_feature_points_mask_erosion_inside_foreground():
    from object_tracker.tracker import extract_feature_points

    gray = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(gray, (20, 20), (60, 60), 200, -1)
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:60, 20:60] = True

    pts = extract_feature_points(gray, (20.0, 20.0, 60.0, 60.0), mask=mask)
    assert pts is not None and len(pts) > 0
    # All points must be strictly inside the original mask
    for pt in pts:
        x, y = int(round(pt[0, 0])), int(round(pt[0, 1]))
        assert mask[y, x], f"Point ({x}, {y}) leaked outside mask"


def test_translate_mask():
    from object_tracker.tracker import translate_mask

    mask = np.zeros((100, 100), dtype=bool)
    mask[20:40, 20:40] = True

    shifted = translate_mask(mask, 10.0, 5.0, (100, 100))
    assert shifted is not None
    assert shifted.shape == (100, 100)
    assert shifted[25, 30]  # Point inside (20+5, 20+10) is True
    assert not shifted[20, 20]  # Old top-left is now False
    assert translate_mask(None, 5.0, 5.0, (100, 100)) is None


def test_pipeline_detect_interval_and_optical_flow(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 10, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    calls = []
    def fake_track_frame(*args):
        calls.append(len(calls))
        return [Detection((10.0, 10.0, 30.0, 30.0), 0.9, 1)]

    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", fake_track_frame)
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "track_optical_flow",
                        lambda prev, curr, points: (0.0, 0.0, points))

    result, paths = pipeline.run_tracking(video, "person", output_dir=tmp_path / "out",
                                          detect_interval=3)
    assert len(calls) == 1
    assert [o.frame_index for o in result.observations] == [0, 1, 2]
    assert [o.track_id for o in result.observations] == [1, 1, 1]
    assert [o.source for o in result.observations] == ["detector", "optical_flow", "optical_flow"]
    assert result.last_seen_frame == 0


def test_pipeline_fps_and_resolution_capping(tmp_path, monkeypatch):
    video = tmp_path / "clip_highres.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 60, (100, 100))
    assert writer.isOpened()
    for _ in range(6):
        writer.write(np.zeros((100, 100, 3), dtype=np.uint8))
    writer.release()

    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: [])
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")

    result, paths = pipeline.run_tracking(video, "person", output_dir=tmp_path / "out",
                                          max_fps=30.0, max_res=50)
    # 60 FPS input capped at 30 FPS -> 3 frames processed out of 6
    assert result.fps == 30.0
    assert result.total_frames == 3


def test_dual_threshold_target_selection():
    # 1. Unlocked target: candidate with 0.18 is below acquisition threshold (0.25)
    sub_candidate = Detection((10, 10, 30, 30), 0.18, 1)
    assert select_target([sub_candidate], None, None, acquire_confidence=0.25) is None

    # 2. Strong candidate with 0.35 is acquired
    strong_candidate = Detection((10, 10, 30, 30), 0.35, 1)
    assert select_target([strong_candidate], None, None, acquire_confidence=0.25) is strong_candidate

    # 3. Once locked on track_id=1, subsequent dip to 0.14 is maintained
    dipped_detection = Detection((12, 12, 32, 32), 0.14, 1)
    assert select_target([dipped_detection], 1, strong_candidate.bbox_xyxy,
                         acquire_confidence=0.25) is dipped_detection


def test_pipeline_dual_threshold_integration(tmp_path, monkeypatch):
    video = tmp_path / "clip_dual_threshold.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 10, (64, 64))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    # Frame 0: acquired at 0.30
    # Frame 1: maintained at 0.14 (below 0.25 acquire threshold, but above 0.10 maintain threshold)
    frames_dets = iter([
        [Detection((10.0, 10.0, 30.0, 30.0), 0.30, 1)],
        [Detection((12.0, 12.0, 32.0, 32.0), 0.14, 1)],
    ])

    called_confs = []
    def fake_track(model, frame, device, conf):
        called_confs.append(conf)
        return next(frames_dets)

    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", fake_track)
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")

    result, paths = pipeline.run_tracking(video, "construction worker", output_dir=tmp_path / "out",
                                          acquire_confidence=0.25, maintain_confidence=0.10, detect_interval=1)

    # Model was polled at maintain_confidence floor (0.10)
    assert called_confs == [0.10, 0.10]
    # Both frames observed!
    assert [o.frame_index for o in result.observations] == [0, 1]
    assert result.observations[0].confidence == 0.30
    assert result.observations[1].confidence == 0.14


def test_format_article():
    from object_tracker.prompt_ensemble import format_article

    assert format_article("excavator") == "an"
    assert format_article("apple") == "an"
    assert format_article("umbrella") == "an"
    assert format_article(" construction worker ") == "a"
    assert format_article("hard hat") == "a"
    assert format_article("Person") == "a"


def test_generate_prompts():
    from object_tracker.prompt_ensemble import generate_prompts

    detection_prompts = generate_prompts("excavator")
    assert len(detection_prompts) == 5
    assert "a cropped photo of an excavator" in detection_prompts
    assert "a photo of the excavator" in detection_prompts

    custom_prompts = generate_prompts("construction worker", templates=["the {query}"])
    assert custom_prompts == ["the construction worker"]


def test_is_base_category():
    from object_tracker.prompt_ensemble import is_base_category

    assert is_base_category("person") is True
    assert is_base_category("Person") is True
    assert is_base_category(" car ") is True
    assert is_base_category("construction worker") is False
    assert is_base_category("safety vest") is False
    assert is_base_category("excavator") is False


def test_compute_prototype_embedding():
    import pytest
    from object_tracker.prompt_ensemble import compute_prototype_embedding

    class DummyModel:
        def get_text_pe(self, prompts):
            return ArrayTensor([[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])

    dummy = DummyModel()
    pe = compute_prototype_embedding(dummy, ["p1", "p2"])
    assert pe.shape == (1, 1, 4)
    np.testing.assert_allclose(pe.norm(dim=-1, keepdim=False).values, [[1.0]], atol=1e-5)

    with pytest.raises(ValueError):
        compute_prototype_embedding(dummy, [])


def test_load_model_ensemble_modes(monkeypatch):
    import sys
    import types
    from object_tracker.detector import load_model

    calls = []

    class MockYOLOE:
        def __init__(self, checkpoint):
            self.checkpoint = checkpoint

        def get_text_pe(self, prompts):
            calls.append(("get_text_pe", prompts))
            return ArrayTensor(np.ones((1, len(prompts), 512), dtype=np.float32))

        def set_classes(self, classes, embeddings=None):
            calls.append(("set_classes", classes, embeddings is not None))

    fake_ultralytics = types.ModuleType("ultralytics")
    setattr(fake_ultralytics, "YOLOE", MockYOLOE)
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    # 1. Open-vocab term with ensemble=True -> should ensemble
    calls.clear()
    load_model("yoloe-26s-seg.pt", "construction worker", ensemble=True)
    assert any(c[0] == "get_text_pe" for c in calls)
    assert calls[-1] == ("set_classes", ["construction worker"], True)

    # 2. Base COCO term with ensemble=True -> should NOT ensemble (safeguard)
    calls.clear()
    load_model("yoloe-26s-seg.pt", "person", ensemble=True)
    assert not any(c[0] == "get_text_pe" for c in calls)
    assert calls[-1] == ("set_classes", ["person"], False)

    # 3. Open-vocab term with ensemble=False -> should NOT ensemble
    calls.clear()
    load_model("yoloe-26s-seg.pt", "construction worker", ensemble=False)
    assert not any(c[0] == "get_text_pe" for c in calls)
    assert calls[-1] == ("set_classes", ["construction worker"], False)


def test_pipeline_ensemble_metadata(tmp_path, monkeypatch):
    video = tmp_path / "clip_ensemble.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 10, (64, 64))
    assert writer.isOpened()
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: [])
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")

    result, paths = pipeline.run_tracking(video, "construction worker", output_dir=tmp_path / "out",
                                          ensemble=True)
    assert result.ensemble is True
    data = json.loads(paths["json"].read_text())
    assert data["ensemble"] is True
