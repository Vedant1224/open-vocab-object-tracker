import pytest

from object_tracker.utils import safe_fps, timestamp_seconds


def test_timestamps_and_fps():
    assert timestamp_seconds(45, 30) == 1.5
    with pytest.raises(ValueError):
        timestamp_seconds(1, 0)
    assert safe_fps(0) == 30
    assert safe_fps(29.97) == 29.97
