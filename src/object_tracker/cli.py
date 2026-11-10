import argparse
import logging

from .detector import DEFAULT_MODEL, MODEL_OPTIONS
from .pipeline import DEFAULT_DETECT_INTERVAL, DEFAULT_MAX_FPS, DEFAULT_MAX_RES, run_tracking


def main() -> None:
    parser = argparse.ArgumentParser(description="Find, segment, and track a queried object in video")

    parser.add_argument("--video", required=True, help="Input MP4 or MOV")
    parser.add_argument("--query", required=True, help="Natural-language object description")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--acquire-confidence", type=float, default=0.25,
                        help="Confidence threshold to acquire target (default: 0.25)")
    parser.add_argument("--maintain-confidence", type=float, default=0.10,
                        help="Confidence threshold to maintain target once locked (default: 0.10)")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Text-prompted YOLOE checkpoint or local weights path. "
                             f"Built-in options: {', '.join(MODEL_OPTIONS)} (default: {DEFAULT_MODEL})")
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--max-fps", type=float, default=DEFAULT_MAX_FPS,
                        help="Cap output video FPS and downsample higher framerates (default: 30.0)")
    parser.add_argument("--max-res", type=int, default=DEFAULT_MAX_RES,
                        help="Cap max frame height in pixels, preserving aspect ratio (default: 720)")
    parser.add_argument("--detect-interval", type=int, default=DEFAULT_DETECT_INTERVAL,
                        help="Run YOLOE segmentation every N frames; intermediate frames use optical flow tracking (default: 3)")
    parser.add_argument("--no-ensemble", action="store_false", dest="ensemble", default=True,
                        help="Disable prompt ensembling (pass bare query directly to detector)")
    parser.add_argument("--track-all", action="store_true",
                        help="Track every detected instance with an ID (runs detection on every frame)")

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    try:
        result, paths = run_tracking(args.video, args.query, args.output_dir,
                                     args.model, args.device, args.show,
                                     max_fps=args.max_fps, max_res=args.max_res,
                                     acquire_confidence=args.acquire_confidence, 
                                     maintain_confidence=args.maintain_confidence,
                                     detect_interval=args.detect_interval,
                                     ensemble=args.ensemble, track_all=args.track_all)
    except (ValueError, FileNotFoundError, RuntimeError, ConnectionError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    print(f"QUERY: {result.query}\nMODEL: {args.model}\nDEVICE: {result.device}\n"
          f"ENSEMBLE: {result.ensemble}\n"
          f"Frames processed: {result.total_frames}\n"
          f"Frames tracked: {result.frames_observed}\n"
          f"Frames detector-confirmed: {result.frames_confirmed}\n"
          f"Frames estimated: {result.frames_estimated}\n"
          f"Runtime: {result.runtime_seconds:.2f} seconds")

    if result.mode == "all":
        print(f"Track IDs: {', '.join(sorted(result.tracks, key=int)) or 'none'}")
    elif result.last_seen_frame is not None:
        last = next(o for o in reversed(result.observations) if o.source == "detector")
        print(f"\nLAST SEEN\nFrame: {last.frame_index}\n"
              f"Time: {last.timestamp_seconds:.2f} seconds\n"
              f"Confidence: {last.confidence:.2f}\n"
              f"Centroid: ({last.centroid[0]:.0f}, {last.centroid[1]:.0f})")
    else:
        print(f'\nNo detections found for "{result.query}". Try a broader description or lower confidence.')
    
    print(f"\nAnnotated video: {paths['video']}\n"
          f"Tracking JSON: {paths['json']}")
    
    if result.last_seen_frame is not None:
        print(f"Last-seen image: {paths['image']}")
