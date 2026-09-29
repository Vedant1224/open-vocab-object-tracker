from pathlib import Path

import cv2


def timestamp_seconds(frame_index: int, fps: float) -> float:
    if fps <= 0:
        raise ValueError("FPS must be positive")
    return frame_index / fps


def safe_fps(value: float) -> float:
    return value if 1 <= value <= 240 else 30.0


def open_video(path: str | Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Video does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    return capture


def make_writer(path: Path, fps: float, size: tuple[int, int]):
    # H.264 plays directly in common browsers; mp4v is a portable OpenCV fallback.
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Cannot create output video: {path}")
