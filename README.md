# Open-Vocabulary Object Search and Tracking in Video

This local beta takes a short MP4 or MOV and a natural-language query, then uses Ultralytics YOLOE-26n segmentation plus BoT-SORT to produce an annotated video, a target trajectory, the last observed frame, and JSON observations. No CUDA, cloud inference, or paid API is required.

## Setup

Verified on an Apple Silicon Mac with Python 3.13.1, Ultralytics 8.4.166, PyTorch 2.14.0, OpenCV 5.0.0.93, NumPy 2.5.3, and Streamlit 1.64.0. The direct dependencies in `pyproject.toml` are pinned to the tested versions.

```bash
cd open-vocab-object-tracker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
```

The first text prompt downloads the official `yoloe-26n-seg.pt` checkpoint and a roughly 242 MB text encoder. Ultralytics also installs its CLIP tokenizer from GitHub on first use. Run the first prompt while online; later runs can use cached resources. The model and encoder are ignored by Git. The webcam helper may need camera permission in macOS Settings.

## Run

Record a real test clip with a black bottle, or put your own short MP4/MOV in `data/input/`:

```bash
python scripts/record_test_video.py
python -m object_tracker.cli --video data/input/black_bottle.mp4 --query "black bottle"
```

Press `q` or space to stop webcam recording early. To use a different object, pass another `--query`; the query is never silently changed. Optional flags include `--confidence 0.25`, `--device auto`, `--device cpu`, `--model yoloe-26n-seg.pt`, `--output-dir`, and `--show`.

For `black_bottle.mp4` and `black bottle`, the CLI writes:

```text
data/output/black_bottle_annotated.mp4
data/output/black_bottle_last_seen.jpg
data/output/black_bottle_tracking.json
```

If there are no observations, it writes the annotated video and JSON, reports that the exact query found nothing, and does not create a misleading last-seen image. JSON contains valid observations only; gaps are not filled with invented positions. The first detection with highest confidence selects the target. Once a track ID is available, that ID takes priority. If it disappears, the pipeline accepts a detected object with at least 0.5 IoU to the last box within two missed frames, provided no competing detection has a nearly equal overlap. It records ID reassignments in JSON. This is conservative short-gap association, not appearance re-identification. A loss longer than two frames splits the drawn trajectory.

## Compare prompts

Run exact queries on the same input and save a CSV and JSON summary of coverage, mean confidence, longest missing run, last-seen time, and ID reassignments:

```bash
python scripts/evaluate_prompts.py --video data/input/black_bottle.mp4 \
  --queries "black bottle" bottle
```

Each query also gets its own annotated video, last-seen image when detected, and tracking JSON. The comparison reports what the model returned; it does not replace one query with another or claim ground-truth accuracy.

On the local 12-frame still-photo smoke clip, both prompts covered 12/12 frames. Mean confidence was 0.780 for `black bottle` and 0.899 for `bottle`. These numbers are a pipeline baseline, not evidence about real-video accuracy.

## UI

```bash
streamlit run app.py
```

Upload a video, enter the query, and click **Track Object**. The UI calls the same pipeline as the CLI.

## Tests

```bash
pytest -q
```

The unit tests do not load or download model weights. A local smoke test used a 12-frame clip made from [this public-domain bottle photo](https://commons.wikimedia.org/wiki/File:Blackbottle.jpg), shifted horizontally between frames. With query `black bottle`, YOLOE-26n produced a mask and a persistent ID in all 12 frames. This tests the application path, but a still-photo animation cannot establish performance on real moving video. Use the webcam helper for that evaluation.

## Device and limitations

`--device auto` probes Apple MPS and uses it when the probe succeeds. If an MPS inference operation fails, the pipeline logs the error and restarts the entire video on CPU, avoiding mixed-device tracking state. CPU is always available. Runtime includes model setup and frame processing.

On this macOS 26.6.2 test environment, PyTorch 2.14.0 reports that MPS is built but unavailable. An explicit MPS tensor operation says macOS 14+ is required, despite the newer OS version. The CLI therefore ran on CPU. This resembles a [reported PyTorch macOS 26 MPS issue](https://github.com/pytorch/pytorch/issues/177819); the app does not force MPS when its probe fails.

Open-vocabulary detections can fail, and color descriptions can be inconsistent. Similar instances can cause ID switches, full occlusion can break a track, and this beta has no sophisticated re-identification. CPU and MPS may be slower than CUDA. The last-seen frame is the last positive detection, not a prediction of where the object went afterward. The output preserves frame count, dimensions, and nominal FPS; it uses H.264 when available, otherwise MPEG-4 Part 2 (`mp4v`).

The design follows the [official YOLOE text-prompt and tracking API](https://docs.ultralytics.com/models/yoloe/). Ultralytics and its model weights have their own license terms; review them before distributing or commercializing the project.
