import json

import object_tracker.tracker as tracker

from object_tracker.results import add_observation, save_json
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


def test_last_seen_and_empty_json(tmp_path):
    result = TrackingResult("black bottle", "test.mp4", 30)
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
    paths = output_paths(tmp_path / "black_bottle.mp4", "black bottle", tmp_path)
    assert paths["video"].name == "black_bottle_annotated.mp4"


def test_mps_failure_restarts_on_cpu(tmp_path, monkeypatch):
    source = tmp_path / "sample.mp4"
    source.touch()
    devices = []

    def fake_run(*args):
        device = args[-2]
        devices.append(device)
        if device == "mps":
            raise RuntimeError("MPS operation unsupported")
        return TrackingResult("bottle", str(source), 30, device="cpu"), {
            "json": tmp_path / "result.json"}

    monkeypatch.setattr(tracker, "choose_device", lambda requested: "mps")
    monkeypatch.setattr(tracker, "_run_once", fake_run)
    result, paths = tracker.run_tracking(source, "bottle")
    assert devices == ["mps", "cpu"]
    assert result.device == "cpu"
    assert json.loads(paths["json"].read_text())["device"] == "cpu"
