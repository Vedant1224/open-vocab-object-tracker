"""Compare model and tracking settings on the same local video without labels."""

import argparse
import csv
import json
from pathlib import Path

from object_tracker import run_tracking
from object_tracker.detector import DEFAULT_MODEL
from object_tracker.evaluation import summarize
from object_tracker.pipeline import DEFAULT_MAX_FPS, DEFAULT_MAX_RES


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare detector settings on one video")
    parser.add_argument("--video", required=True)
    parser.add_argument("--query", required=True)
    parser.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    parser.add_argument("--intervals", nargs="+", type=int, default=[1, 3, 5])
    parser.add_argument("--ensemble-modes", nargs="+", choices=["on", "off"], default=["on", "off"])
    parser.add_argument("--max-fps", type=float, default=DEFAULT_MAX_FPS)
    parser.add_argument("--max-res", type=int, default=DEFAULT_MAX_RES)
    parser.add_argument("--output-dir", default="data/output/benchmark")
    args = parser.parse_args()

    if any(interval < 1 for interval in args.intervals):
        parser.error("Intervals must be at least 1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for model in args.models:
        for interval in args.intervals:
            for mode in args.ensemble_modes:
                run_dir = output_dir / f"{Path(model).stem}_interval{interval}_{mode}"
                result, _ = run_tracking(
                    args.video, args.query, output_dir=run_dir,
                    checkpoint=model, detect_interval=interval, ensemble=(mode == "on"),
                    max_fps=args.max_fps, max_res=args.max_res,
                )
                row = {"model": model, "detect_interval": interval, "ensemble": mode,
                       **summarize(result)}
                rows.append(row)
                print(f"{model} · interval {interval} · ensemble {mode}: "
                      f"{row['confirmed_frames']} confirmed, {row['estimated_frames']} estimated, "
                      f"{row['runtime_seconds']:.2f} s")

    csv_path = output_dir / "settings_comparison.csv"
    json_path = output_dir / "settings_comparison.json"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "track_ids": ",".join(map(str, row["track_ids"]))})
    json_path.write_text(json.dumps({"video": str(Path(args.video).resolve()),
                                     "query": args.query, "runs": rows}, indent=2) + "\n")
    print(f"Comparison CSV: {csv_path}\nComparison JSON: {json_path}")


if __name__ == "__main__":
    main()
