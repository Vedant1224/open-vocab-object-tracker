import csv
import importlib.util
import json
import sys
from pathlib import Path

from object_tracker.types import ObjectObservation, TrackingResult


def test_benchmark_runs_full_grid_without_overwriting_outputs(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_settings.py"
    spec = importlib.util.spec_from_file_location("benchmark_settings", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    calls = []

    def fake_run(video, query, **options):
        calls.append(options)
        result = TrackingResult(query, video, 5, total_frames=3)
        result.observations.append(ObjectObservation(0, 0.0, 1, .8, (0, 0, 5, 5), (2.5, 2.5)))
        result.last_seen_frame = 0
        result.last_seen_timestamp = 0.0
        return result, {}

    monkeypatch.setattr(module, "run_tracking", fake_run)
    monkeypatch.setattr(sys, "argv", [str(script), "--video", "clip.mp4", "--query", "person",
                                     "--models", "n.pt", "s.pt", "--intervals", "1", "3",
                                     "--output-dir", str(tmp_path)])
    module.main()

    assert len(calls) == 8
    assert len({str(call["output_dir"]) for call in calls}) == 8
    assert {call["detect_interval"] for call in calls} == {1, 3}
    assert {call["ensemble"] for call in calls} == {True, False}
    with (tmp_path / "settings_comparison.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 8
    assert len(json.loads((tmp_path / "settings_comparison.json").read_text())["runs"]) == 8
