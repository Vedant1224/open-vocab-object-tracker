import json

import cv2
import numpy as np

import object_tracker.tracker as tracker

from object_tracker.results import add_observation, save_json
from object_tracker.models import DEFAULT_MODEL, MODEL_OPTIONS
from object_tracker.tracker import output_paths, select_target
from object_tracker.types import Detection, ObjectObservation, TrackingResult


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
        device = args[-2]
        devices.append(device)
        if device == "mps":
            raise RuntimeError("MPS operation unsupported")
        return TrackingResult("person", str(source), 30, device="cpu"), {
            "json": tmp_path / "result.json"}

    monkeypatch.setattr(tracker, "choose_device", lambda requested: "mps")
    monkeypatch.setattr(tracker, "_run_once", fake_run)
    result, paths = tracker.run_tracking(source, "person")
    assert devices == ["mps", "cpu"]
    assert result.device == "cpu"
    assert json.loads(paths["json"].read_text())["device"] == "cpu"


def test_default_model_is_selectable_and_used(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()
    checkpoints = []

    def fake_run(video, query, output_dir, checkpoint, confidence, device, show):
        checkpoints.append(checkpoint)
        return TrackingResult(query, str(video), 30, device=device), {
            "json": tmp_path / "result.json"}

    monkeypatch.setattr(tracker, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(tracker, "_run_once", fake_run)
    tracker.run_tracking(source, "person")
    tracker.run_tracking(source, "person", checkpoint="yoloe-26m-seg.pt")
    assert DEFAULT_MODEL in MODEL_OPTIONS
    assert checkpoints == [DEFAULT_MODEL, "yoloe-26m-seg.pt"]


def test_pipeline_rebinds_only_to_observed_short_gap_detection(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    observations = iter([
        [Detection((10, 10, 30, 30), .8, 1)],
        [],
        [Detection((11, 10, 31, 30), .7, 2)],
    ])
    monkeypatch.setattr(tracker, "load_model", lambda *args: object())
    monkeypatch.setattr(tracker, "track_frame", lambda *args: next(observations))
    monkeypatch.setattr(tracker, "choose_device", lambda requested: "cpu")
    result, paths = tracker.run_tracking(video, "person", output_dir=tmp_path / "out")
    assert [o.frame_index for o in result.observations] == [0, 2]
    assert [o.track_id for o in result.observations] == [1, 2]
    assert result.id_reassignments == 1
    assert json.loads(paths["json"].read_text())["id_reassignments"] == 1
    assert json.loads(paths["json"].read_text())["model_checkpoint"] == DEFAULT_MODEL
