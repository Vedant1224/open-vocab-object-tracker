# Open-Vocabulary Object Search and Tracking in Video

This local beta takes an MP4 or MOV and an object description, then uses Ultralytics YOLOE segmentation and BoT-SORT tracking to produce an annotated video, a target trajectory, the last observed frame, and JSON observations. It runs locally without a paid API.

## Setup

Verified on an Apple Silicon Mac with Python 3.13.1, Ultralytics 8.4.166, PyTorch 2.14.0, OpenCV 5.0.0.93, NumPy 2.5.3, and Streamlit 1.64.0. Direct dependencies are pinned in `pyproject.toml`.

```bash
cd open-vocab-object-tracker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[test]'
```

After pulling code changes into an existing checkout, rerun `python -m pip install '.[test]'` in the active virtual environment so the CLI uses the current package.

The first run downloads the selected YOLOE checkpoint and the text encoder. Ultralytics may also install its CLIP tokenizer from GitHub. Run the first prompt while online; later runs can use cached resources. Model weights are ignored by Git. The webcam helper may need camera permission in macOS Settings.

## Run

Put an MP4 or MOV in `data/input/`, or record a short webcam clip:

```bash
python scripts/record_test_video.py
python -m object_tracker --video data/input/webcam_sample.mp4 --query "person"
```

Press `q` or space to stop recording. The query is used exactly as entered. For a worksite video, try `person`, `construction worker`, or an object such as `excavator`. The output files are named from the input video and query; for the command above, they are:

```text
data/output/webcam_sample_person_annotated.mp4
data/output/webcam_sample_person_last_seen.jpg
data/output/webcam_sample_person_tracking.json
```

If there are no detections, the app still writes an annotated video and JSON, but does not create a last-seen image. Each JSON observation includes `source`: `detector` for a model-confirmed sighting or `optical_flow` for an estimate between detections. The last-seen frame and image use detector sightings only. Target acquisition requires a higher confidence threshold (`--acquire-confidence 0.25` by default) to lock onto the initial target. Once locked, dual-threshold detection uses a lower retention threshold (`--maintain-confidence 0.10` by default) to hold onto the target through brief occlusions, shadows, or viewpoint changes. After a brief gap, the tracker can reconnect a detection with strong bounding-box overlap. Intermediate frames between YOLOE detections use Lucas-Kanade optical flow when valid feature points remain. A track expires after two missed detector passes.

Prompt ensembling via text-embedding averaging fills templates with the supplied query term, averaging their embeddings into a prototype vector at load time. This is enabled by default but disabled for queries recognized as base COCO classes. Pass `--no-ensemble` in the CLI or uncheck the toggle in the UI to instead use raw query strings directly.

## Choose a model

The default is **YOLOE-26s**, a balanced choice. Select a checkpoint in the Streamlit app or pass `--model` in the CLI:

| Checkpoint | Use case |
| --- | --- |
| `yoloe-26n-seg.pt` | Smallest 26 model; useful for quick iteration |
| `yoloe-26s-seg.pt` | Balanced default |
| `yoloe-26m-seg.pt` | More visual capacity, slower |
| `yoloe-26l-seg.pt` | Larger and slower |
| `yoloe-26x-seg.pt` | Largest and slowest |
| `yoloe-11s-seg.pt` | Alternate YOLOE family with a different text encoder |
| `yoloe-11m-seg.pt` | Larger 11-family model with that text encoder |
| `yoloe-11l-seg.pt` | Largest listed 11-family model with that text encoder |

```bash
python -m object_tracker --video data/input/worksite.mp4 --query "person" --model yoloe-26m-seg.pt
```

The `n/s/m/l/x` choice changes model size and may improve visual detection, at a cost in memory and runtime. It is not a switch to a more capable language model. The 11s family uses a different text encoder; compare it on your own clips before assuming it understands a description better. A local text-prompted YOLOE checkpoint path can also be supplied to `--model`. Prompt-free (`-pf`) weights are incompatible with this app's text-query path. See the [official YOLOE model list](https://docs.ultralytics.com/models/yoloe/) for checkpoint details.

Other options include `--acquire-confidence 0.25`, `--maintain-confidence 0.10`, `--detect-interval 3`, `--max-fps 30.0`, `--max-res 720`, `--no-ensemble`, `--track-all`, `--device auto`, `--device cpu`, `--output-dir`, and `--show`. The CLI, UI, and prompt comparison use the same defaults: YOLOE-26s, detection every 3 output frames, 30 FPS cap, and 720 px height cap.

## Track multiple objects

Use `--track-all` or select **Track all matching objects** in the UI to record every matching instance with a BoT-SORT track ID. This mode runs YOLOE on every output frame and ignores the detection interval. The annotated video shows all assigned IDs, and JSON stores observations under `tracks` by ID. In the UI, choose an ID after processing to view its trajectory. Detections without an assigned ID are omitted because they cannot form a persistent track. All-track files have `_all` in their names so they do not replace single-target output.

```bash
python -m object_tracker --video data/input/worksite.mp4 --query person --track-all
```

## Compare prompts

Run descriptions on the same video and save CSV and JSON summaries of tracked and detector-confirmed frames, mean detector confidence, missing runs, last-seen time, and ID reassignments:

```bash
python scripts/evaluate_prompts.py --video data/input/worksite.mp4 \
  --queries "construction worker" person --model yoloe-26s-seg.pt
```

The comparison reports model outputs, not ground-truth accuracy. Broader descriptions such as `person` can be easier to detect than a specific role. To compare checkpoints fairly, run the same video and query with each `--model` option, give each run a different `--output-dir`, and inspect the annotated videos and JSON. The comparison script accepts `--detect-interval`, `--max-fps`, and `--max-res` to match the main app. First-run download time is included in runtime.

To compare model sizes, detection intervals, and prompt ensembling in one run:

```bash
python scripts/benchmark_settings.py --video data/input/worksite.mp4 --query person \
  --models yoloe-26n-seg.pt yoloe-26s-seg.pt --intervals 1 3 5
```

This writes separate annotated outputs for each setting plus `settings_comparison.csv` and `.json`. Coverage, confidence, and speed are diagnostic measurements; accuracy requires labeled ground truth.

## UI

```bash
streamlit run app.py
```

Upload a video, enter an object description, select a detection model, optionally adjust acquisition/retention confidence sliders or resolution/framerate limits, and click **Track Object**. The UI uses the same pipeline as the CLI.

## Tests and limitations

```bash
pytest -q
```

Unit tests do not load model weights. GitHub Actions runs the test suite on pushes and pull requests. `--device auto` probes Apple MPS, falls back to CPU when unavailable, and restarts the full video on CPU if MPS inference fails. On the tested macOS environment, MPS is built into PyTorch but unavailable, so inference ran on CPU.

Open-vocabulary detections can fail. Similar objects can cause ID switches, and full occlusion can break a track. Optical flow estimates are not new detector confirmations. By default, output is capped at 30 FPS and 720 px height, so high-rate or high-resolution inputs are downsampled. The output uses H.264 when available or MPEG-4 Part 2 (`mp4v`) otherwise. Review Ultralytics and model-weight license terms before distributing or commercializing the project.
