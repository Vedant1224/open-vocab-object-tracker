"""Record a short webcam MP4. Press q or space to finish early."""

import argparse
import time
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--output", default="data/input/webcam_sample.mp4")
    parser.add_argument("--seconds", type=float, default=15)

    args = parser.parse_args()

    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise SystemExit("Camera unavailable. Check macOS camera permissions, or provide an existing MP4/MOV.")

    fps = 30.0
    width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = getattr(cv2, "VideoWriter_fourcc", None) or getattr(cv2.VideoWriter, "fourcc", None)
    
    writer = cv2.VideoWriter(str(target), fourcc(*"mp4v") if fourcc else 0, fps, (width, height))
    if not writer.isOpened():
        camera.release()
        raise SystemExit(f"Could not create {target}")

    start = time.monotonic()
    count = 0
    try:
        while time.monotonic() - start < args.seconds:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit("Camera stopped delivering frames.")

            writer.write(frame)
            count += 1

            cv2.imshow("Recording — press q or space to stop", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord(" ")):
                break
    finally:
        camera.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Saved {count} frames to {target}")


if __name__ == "__main__":
    main()
