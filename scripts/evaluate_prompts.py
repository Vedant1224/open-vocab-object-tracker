"""Run each prompt exactly as supplied, then compare tracking coverage."""

import argparse
from pathlib import Path

from object_tracker import DEFAULT_MODEL, run_tracking
from object_tracker.evaluation import save_comparison, summarize
from object_tracker.pipeline import DEFAULT_DETECT_INTERVAL, DEFAULT_MAX_FPS, DEFAULT_MAX_RES


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare YOLOE prompts on one local video")

    parser.add_argument("--video", required=True)
    parser.add_argument("--queries", nargs="+", required=True,
                        help='Quote each prompt, e.g. --queries "construction worker" person')
    parser.add_argument("--acquire-confidence", type=float, default=0.25,
                        help="Acquisition confidence threshold (default: 0.25)")
    parser.add_argument("--maintain-confidence", type=float, default=0.10,
                        help="Retention confidence threshold (default: 0.10)")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="data/output")
    parser.add_argument("--detect-interval", type=int, default=DEFAULT_DETECT_INTERVAL)
    parser.add_argument("--max-fps", type=float, default=DEFAULT_MAX_FPS)
    parser.add_argument("--max-res", type=int, default=DEFAULT_MAX_RES)
    parser.add_argument("--no-ensemble", action="store_false", dest="ensemble", default=True,
                        help="Disable prompt ensembling (pass bare query directly to detector)")

    args = parser.parse_args()
    if len(set(args.queries)) != len(args.queries):
        parser.error("Queries must be unique")

    rows = []
    for query in args.queries:
        result, _ = run_tracking(args.video, query, output_dir=args.output_dir,
                                 checkpoint=args.model, device=args.device,
                                 acquire_confidence=args.acquire_confidence,
                                 maintain_confidence=args.maintain_confidence,
                                 ensemble=args.ensemble, detect_interval=args.detect_interval,
                                 max_fps=args.max_fps, max_res=args.max_res)
        row = summarize(result)
        rows.append(row)

        print(f"{query}: {row['observed_frames']}/{row['total_frames']} frames "
              f"({row['coverage_percent']:.1f}%), last seen {row['last_seen_seconds']}")

    base = Path(args.output_dir) / f"{Path(args.video).stem}_prompt_comparison"
    save_comparison(rows, base.with_suffix(".csv"), base.with_suffix(".json"),
                    str(Path(args.video).resolve()), args.model, args.acquire_confidence)

    print(f"Comparison CSV: {base.with_suffix('.csv')}")
    print(f"Comparison JSON: {base.with_suffix('.json')}")


if __name__ == "__main__":
    main()
