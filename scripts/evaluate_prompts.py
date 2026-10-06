"""Run each prompt exactly as supplied, then compare tracking coverage."""

import argparse
from pathlib import Path

from object_tracker import run_tracking
from object_tracker.evaluation import save_comparison, summarize
from object_tracker.models import DEFAULT_MODEL


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare YOLOE prompts on one local video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--queries", nargs="+", required=True,
                        help='Quote each prompt, e.g. --queries "construction worker" person')
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="data/output")
    args = parser.parse_args()
    if len(set(args.queries)) != len(args.queries):
        parser.error("Queries must be unique")
    rows = []
    for query in args.queries:
        result, _ = run_tracking(args.video, query, args.output_dir, args.model,
                                 args.confidence, args.device)
        row = summarize(result)
        rows.append(row)
        print(f"{query}: {row['observed_frames']}/{row['total_frames']} frames "
              f"({row['coverage_percent']:.1f}%), last seen {row['last_seen_seconds']}")
    base = Path(args.output_dir) / f"{Path(args.video).stem}_prompt_comparison"
    save_comparison(rows, base.with_suffix(".csv"), base.with_suffix(".json"),
                    str(Path(args.video).resolve()), args.model, args.confidence)
    print(f"Comparison CSV: {base.with_suffix('.csv')}")
    print(f"Comparison JSON: {base.with_suffix('.json')}")


if __name__ == "__main__":
    main()
