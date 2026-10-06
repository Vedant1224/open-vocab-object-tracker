import argparse
import logging

from .models import DEFAULT_MODEL, MODEL_OPTIONS
from .tracker import run_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Find, segment, and track a queried object in video")
    parser.add_argument("--video", required=True, help="Input MP4 or MOV")
    parser.add_argument("--query", required=True, help="Natural-language object description")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Text-prompted YOLOE checkpoint or local weights path. "
                             f"Built-in options: {', '.join(MODEL_OPTIONS)} (default: {DEFAULT_MODEL})")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        result, paths = run_tracking(args.video, args.query, args.output_dir,
                                     args.model, args.confidence, args.device, args.show)
    except (ValueError, FileNotFoundError, RuntimeError, ConnectionError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"QUERY: {result.query}\nMODEL: {args.model}\nDEVICE: {result.device}\n"
          f"Frames processed: {result.total_frames}\n"
          f"Frames observed: {result.frames_observed}\n"
          f"Runtime: {result.runtime_seconds:.2f} seconds")
    if result.observations:
        last = result.observations[-1]
        print(f"\nLAST SEEN\nFrame: {last.frame_index}\n"
              f"Time: {last.timestamp_seconds:.2f} seconds\n"
              f"Confidence: {last.confidence:.2f}\n"
              f"Centroid: ({last.centroid[0]:.0f}, {last.centroid[1]:.0f})")
    else:
        print(f'\nNo detections found for "{result.query}". Try a broader description or lower confidence.')
    print(f"\nAnnotated video: {paths['video']}\n"
          f"Tracking JSON: {paths['json']}")
    if result.observations:
        print(f"Last-seen image: {paths['image']}")


if __name__ == "__main__":
    main()
