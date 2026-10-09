import pytest

from object_tracker.utils import safe_fps, timestamp_seconds


def test_timestamps_and_fps():
    assert timestamp_seconds(45, 30) == 1.5
    with pytest.raises(ValueError):
        timestamp_seconds(1, 0)
    assert safe_fps(0) == 30
    assert safe_fps(29.97) == 29.97
    assert safe_fps(240) == 240
    assert safe_fps(241) == 30


def test_scaled_dimensions():
    from object_tracker.utils import compute_scaled_dimensions

    # Uncapped or smaller
    assert compute_scaled_dimensions(1920, 1080, None) == (1920, 1080)
    assert compute_scaled_dimensions(1280, 720, 720) == (1280, 720)
    assert compute_scaled_dimensions(640, 480, 720) == (640, 480)

    # Downscaled to 720p with even dimensions preserved
    w, h = compute_scaled_dimensions(1920, 1080, 720)
    assert h == 720
    assert w == 1280
    assert w % 2 == 0 and h % 2 == 0

    # Ensure odd dimensions round to even
    w_odd, h_odd = compute_scaled_dimensions(1001, 501, 250)
    assert w_odd % 2 == 0 and h_odd % 2 == 0
