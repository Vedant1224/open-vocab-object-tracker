import numpy as np

from object_tracker.trajectory import bbox_centroid, iou, mask_centroid, trajectory_segments
from object_tracker.types import ObjectObservation


def obs(frame, point):
    return ObjectObservation(frame, frame / 30, 1, 0.8, (0, 0, 2, 2), point)


def test_centroids():
    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 2:4] = True
    assert mask_centroid(mask) == (2.5, 1.5)
    assert mask_centroid(np.zeros((2, 2), dtype=bool)) is None
    assert bbox_centroid((10, 20, 30, 40)) == (20, 30)


def test_gaps_and_iou():
    assert trajectory_segments([obs(0, (1, 1)), obs(1, (2, 2)), obs(5, (6, 6))]) == [
        [(1, 1), (2, 2)], [(6, 6)]]
    assert iou((0, 0, 2, 2), (1, 1, 3, 3)) == 1 / 7
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0
