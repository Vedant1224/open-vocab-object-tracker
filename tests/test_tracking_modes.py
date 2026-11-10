"""Video-level regressions for detector sightings, estimates, and all-track mode."""

import json

import cv2
import numpy as np
import pytest

import object_tracker.pipeline as pipeline
from object_tracker.types import Detection


def make_video(path, frames=12):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 6, (64, 64))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def stub_model(monkeypatch, detections):
    calls = iter(detections)
    monkeypatch.setattr(pipeline, "choose_device", lambda requested: "cpu")
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "track_frame", lambda *args: next(calls))


def test_lost_track_expires_and_last_seen_is_confirmed(tmp_path, monkeypatch):
    video = make_video(tmp_path / "lost.mp4")
    stub_model(monkeypatch, [[Detection((10, 10, 30, 30), .9, 1)], [], [], []])
    monkeypatch.setattr(pipeline, "track_optical_flow",
                        lambda prev, curr, points: (0.0, 0.0, points))

    result, paths = pipeline.run_tracking(video, "person", tmp_path / "out", detect_interval=3)

    assert result.total_frames == 12
    assert [o.frame_index for o in result.observations] == [0, 1, 2, 4, 5]
    assert result.frames_confirmed == 1
    assert result.frames_estimated == 4
    assert result.last_seen_frame == 0
    assert result.last_seen_timestamp == 0.0
    assert paths["image"].is_file()
    data = json.loads(paths["json"].read_text())
    assert data["observations"][-1]["source"] == "optical_flow"
    assert data["last_seen_frame"] == 0


def test_flow_failure_does_not_create_stale_observations(tmp_path, monkeypatch):
    video = make_video(tmp_path / "flat.mp4", frames=3)
    stub_model(monkeypatch, [[Detection((10, 10, 30, 30), .9, 1)]])
    monkeypatch.setattr(pipeline, "track_optical_flow",
                        lambda prev, curr, points: (0.0, 0.0, None))

    result, _ = pipeline.run_tracking(video, "person", tmp_path / "out", detect_interval=3)
    assert [o.frame_index for o in result.observations] == [0]
    assert result.frames_estimated == 0


def test_reacquisition_after_expiry_counts_id_change(tmp_path, monkeypatch):
    video = make_video(tmp_path / "reentry.mp4", frames=4)
    stub_model(monkeypatch, [
        [Detection((10, 10, 30, 30), .9, 1)], [], [],
        [Detection((40, 10, 60, 30), .8, 2)],
    ])

    result, _ = pipeline.run_tracking(video, "person", tmp_path / "out", detect_interval=1)
    assert [o.track_id for o in result.observations] == [1, 2]
    assert result.id_reassignments == 1
    assert result.last_seen_frame == 3


def test_all_track_mode_records_each_id_and_separate_outputs(tmp_path, monkeypatch):
    video = make_video(tmp_path / "people.mp4", frames=3)
    stub_model(monkeypatch, [
        [Detection((0, 0, 20, 20), .8, 1), Detection((30, 30, 50, 50), .7, 2)],
        [Detection((1, 0, 21, 20), .8, 1), Detection((31, 30, 51, 50), .6, 2)],
        [Detection((2, 0, 22, 20), .8, 1), Detection((32, 30, 52, 50), .2, 2),
         Detection((20, 20, 30, 30), .9, None)],
    ])

    result, paths = pipeline.run_tracking(video, "person", tmp_path / "out",
                                          detect_interval=3, track_all=True)

    assert result.mode == "all"
    assert result.total_frames == 3
    assert result.frames_confirmed == 3
    assert result.frames_estimated == 0
    assert list(result.tracks) == ["1", "2"]
    assert [o.frame_index for o in result.tracks["1"]] == [0, 1, 2]
    assert [o.frame_index for o in result.tracks["2"]] == [0, 1]
    assert result.last_seen_frame == 2
    assert paths["video"].is_file() and paths["image"].is_file()
    assert "_all_" in paths["video"].name
    assert json.loads(paths["json"].read_text())["tracks"]["2"][1]["track_id"] == 2


def test_invalid_interval_is_rejected(tmp_path):
    video = make_video(tmp_path / "clip.mp4", frames=1)
    with pytest.raises(ValueError, match="Detection interval"):
        pipeline.run_tracking(video, "person", detect_interval=0)
