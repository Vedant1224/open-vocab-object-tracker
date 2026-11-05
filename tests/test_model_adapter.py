from types import SimpleNamespace

import numpy as np

from object_tracker.detector import extract_detections
from object_tracker.trajectory import mask_centroid


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def int(self):
        return FakeTensor(self.value.astype(int))

    def tolist(self):
        return self.value.tolist()


def test_mask_polygon_uses_original_frame_coordinates():
    class Boxes:
        xyxy = FakeTensor([[10, 30, 30, 50]])
        conf = FakeTensor([0.8])
        id = FakeTensor([7])

        def __len__(self):
            return 1

    masks = SimpleNamespace(xy=[np.array([[10, 30], [30, 30], [30, 50], [10, 50]])])
    detections = extract_detections(SimpleNamespace(boxes=Boxes(), masks=masks), (100, 100))
    assert len(detections) == 1
    assert detections[0].track_id == 7
    assert detections[0].mask is not None
    assert detections[0].mask.shape == (100, 100)
    assert mask_centroid(detections[0].mask) == (20, 40)
