import json

import cv2
import numpy as np

import object_tracker.pipeline as pipeline

from object_tracker.detector import DEFAULT_MODEL, MODEL_OPTIONS
from object_tracker.pipeline import output_paths, run_tracking
from object_tracker.tracker import select_target
from object_tracker.types import Detection, ObjectObservation, TrackingResult
from object_tracker.utils import add_observation, save_json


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
        device = args[5]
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

    def fake_run(video, query, output_dir, checkpoint, confidence, device, show, *args):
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
    result, paths = pipeline.run_tracking(video, "person", output_dir=tmp_path / "out")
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


def test_kalman_box_tracker_motion():
    from object_tracker.tracker import KalmanBoxTracker

    tracker = KalmanBoxTracker((10.0, 10.0, 30.0, 30.0))
    # Predict with small dt: box should be nearly identical initially
    box1 = tracker.predict(dt=0.033)
    assert abs(box1[0] - 10.0) < 1.0 and abs(box1[2] - 30.0) < 1.0

    # Measurement update with motion (shifted right by 10 px in 0.1s -> velocity ~ 100 px/s)
    tracker.update((20.0, 10.0, 40.0, 30.0))
    # Next prediction should project continuing rightward motion
    box2 = tracker.predict(dt=0.1)
    assert box2[0] > 15.0


def test_warp_mask():
    from object_tracker.tracker import warp_mask

    # Create 100x100 frame with 20x20 mask at (10, 10, 30, 30)
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:30, 10:30] = True

    # Warp to destination (20, 20, 40, 40)
    warped = warp_mask(mask, (10, 10, 30, 30), (20, 20, 40, 40), (100, 100))
    assert warped is not None
    assert warped.shape == (100, 100)
    assert warped[25, 25]  # Point inside new box is True
    assert not warped[5, 5]  # Outside is False

    # Empty mask returns None
    assert warp_mask(None, (0, 0, 10, 10), (10, 10, 20, 20), (100, 100)) is None


def test_pipeline_detect_interval_and_kalman(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    writer = cv2.VideoWriter(str(video), fourcc(*"mp4v") if fourcc else 0, 10, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()

    # Model track called only once because detect_interval=3
    calls = []
    def fake_track_frame(*args):
        calls.append(len(calls))
        return [Detection((10.0, 10.0, 30.0, 30.0), 0.9, 1)]

    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", fake_track_frame)
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")

    result, paths = pipeline.run_tracking(video, "person", output_dir=tmp_path / "out",
                                          detect_interval=3)
    # Neural detector called only once for 3 frames!
    assert len(calls) == 1
    # All 3 frames have observations thanks to Kalman prediction on frames 1 and 2
    assert [o.frame_index for o in result.observations] == [0, 1, 2]
    assert [o.track_id for o in result.observations] == [1, 1, 1]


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

