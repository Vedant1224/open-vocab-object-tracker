# Final report settings study

This folder contains the seven measured runs used in the December 10, 2026
final report. The CSV is a compact copy of the benchmark summaries; the
annotated MP4 and observation JSON from every run are under the ignored
`data/output/final_report_bench_720/` and `data/output/final_report_bench_480/`
directories on the machine that ran the study.

These runs used source revision `abcb697`, before the December 9 appearance
re-identification changes were pulled into the local checkout. They measure
the model, detection-interval, and resolution choices for that revision and
do not measure the new re-identification layer. The commands below run against
the current code unless that earlier revision is checked out.

`reid_smoke.csv` records one full-video run with the merged December 9 code
and re-identification enabled by default. It completed successfully, but the
clip has no labeled identity transitions, so this is an integration check,
not evidence that re-identification improves tracking accuracy. Its runtime
should not be compared with the earlier single-run timings.

## Input and environment

- Input: `data/input/upload_3b6b8a7c.mov` (20.6547 s, 1920 x 1080,
  1,239 source frames at about 60 FPS).
- SHA-256:
  `80049c93faf3e1809c7a45f74454b74806eac6f31ab8ec272e7016fc2e5e47b3`.
- Query: `construction worker`.
- Acquisition/retention confidence: 0.25 / 0.10 (project defaults).
- Prompt ensembling: on. Single-target mode.
- Hardware inference: CPU on the local Apple-silicon Mac.
- Temporary Python 3.12.12 environment with Ultralytics 8.4.166,
  PyTorch 2.9.0, OpenCV 4.14.0, NumPy 2.5.5, and lap 0.5.13.
- `KMP_DUPLICATE_LIB_OK=TRUE` was set to work around a duplicate OpenMP
  runtime conflict in this temporary Conda-backed environment. These are
  exploratory, single-run timing results, not hardware-independent benchmarks.

The source video and model weights are not committed to the public repository.
The video must accompany the Gradescope submission, or a working shareable
link must be listed in the submission README. A fresh environment may need to
download the YOLOE weights and text encoder before running the study.

## Commands

From the repository root, in an environment with the project dependencies:

```bash
PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE python scripts/benchmark_settings.py \
  --video data/input/upload_3b6b8a7c.mov \
  --query "construction worker" \
  --models yoloe-26n-seg.pt yoloe-26s-seg.pt \
  --intervals 1 3 5 --ensemble-modes on \
  --max-fps 30 --max-res 720 \
  --output-dir data/output/final_report_bench_720

PYTHONPATH=src KMP_DUPLICATE_LIB_OK=TRUE python scripts/benchmark_settings.py \
  --video data/input/upload_3b6b8a7c.mov \
  --query "construction worker" \
  --models yoloe-26s-seg.pt \
  --intervals 3 --ensemble-modes on \
  --max-fps 30 --max-res 480 \
  --output-dir data/output/final_report_bench_480
```

The environment variable for the OpenMP workaround is specific to the
temporary environment above; use it only if the same conflict occurs.

For the merged-code smoke run, we used the second command with
`--max-res 720` and `--output-dir data/output/final_report_smoke_reid`.

## Reading the CSV

- `coverage_percent` counts frames with either a detector observation or an
  optical-flow estimate. It does **not** measure whether the object is correct.
- `confirmed_frames` counts detector-confirmed observations. The count falls
  mechanically when detector passes are less frequent, so compare it alongside
  the configured interval and `estimated_frames`.
- `mean_confidence` averages model confidence on confirmed observations only.
  Confidence is not precision or accuracy.
- `id_reassignments` counts changes in the tracker ID returned by the model;
  zero changes is not evidence that identity was always correct.
- `runtime_seconds` includes loading, processing, and writing. Each setting
  was run once; first-run caching and background load can affect timing.

The three post-midterm iterations were (1) model size, (2) detector interval,
and (3) maximum video height. All other tested settings were held fixed within
each comparison. The final report states the decisions and their limitations.
