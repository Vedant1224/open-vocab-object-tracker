import csv
import json

from object_tracker.evaluation import longest_missing_run, save_comparison, summarize
from object_tracker.types import ObjectObservation, TrackingResult


def observation(frame: int, confidence: float) -> ObjectObservation:
    return ObjectObservation(frame, frame / 5, 1, confidence, (0, 0, 5, 5), (2.5, 2.5))


def test_summary_counts_gaps_and_missing_detections():
    result = TrackingResult("construction worker", "clip.mp4", 5, total_frames=8)
    result.observations = [observation(1, .8), observation(2, .6), observation(6, .7)]
    result.last_seen_frame = 6
    result.last_seen_timestamp = 1.2
    assert longest_missing_run(result) == 3
    row = summarize(result)
    assert row["coverage_percent"] == 37.5
    assert row["mean_confidence"] == .7
    assert row["track_ids"] == [1]
    empty = TrackingResult("person", "clip.mp4", 5, total_frames=8)
    assert summarize(empty)["longest_missing_run"] == 8
    assert summarize(empty)["mean_confidence"] is None


def test_comparison_writes_csv_and_json(tmp_path):
    row = summarize(TrackingResult("person", "clip.mp4", 5, total_frames=2))
    csv_path = tmp_path / "comparison.csv"
    json_path = tmp_path / "comparison.json"
    save_comparison([row], csv_path, json_path, "clip.mp4", "model.pt", .25)
    with csv_path.open(newline="") as handle:
        assert list(csv.DictReader(handle))[0]["query"] == "person"
    assert json.loads(json_path.read_text())["queries"][0]["observed_frames"] == 0


def test_summary_keeps_estimates_out_of_detector_confidence():
    result = TrackingResult("person", "clip.mp4", 5, total_frames=3)
    result.observations = [observation(0, .8),
                           ObjectObservation(1, .2, 1, .8, (0, 0, 5, 5), (2.5, 2.5),
                                             source="optical_flow")]
    row = summarize(result)
    assert row["observed_frames"] == 2
    assert row["confirmed_frames"] == 1
    assert row["estimated_frames"] == 1
    assert row["mean_confidence"] == .8
