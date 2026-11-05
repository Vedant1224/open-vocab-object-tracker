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

If there are no observations, the app still writes an annotated video and JSON, but does not create a last-seen image. JSON contains observed positions only. Target acquisition requires a higher confidence threshold (`--acquire-confidence 0.25` by default) to lock onto the initial target. Once locked, dual-threshold detection uses a lower retention threshold (`--maintain-confidence 0.10` by default) to hold onto the target through brief occlusions, shadows, or viewpoint changes. After a brief gap, the tracker can reconnect a detection with strong bounding-box overlap. Intermediate frames between YOLOE detections are tracked using Lucas-Kanade optical flow.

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

Other options include `--acquire-confidence 0.25`, `--maintain-confidence 0.10`, `--detect-interval 3`, `--max-fps 30.0`, `--max-res 720`, `--no-ensemble`, `--device auto`, `--device cpu`, `--output-dir`, and `--show`.

## Compare prompts

Run descriptions on the same video and save CSV and JSON summaries of coverage, mean confidence, missing runs, last-seen time, and ID reassignments:

```bash
python scripts/evaluate_prompts.py --video data/input/worksite.mp4 \
  --queries "construction worker" person --model yoloe-26s-seg.pt
```

The comparison reports model outputs, not ground-truth accuracy. Broader descriptions such as `person` can be easier to detect than a specific role. To compare checkpoints fairly, run the same video and query with each `--model` option, give each run a different `--output-dir`, and inspect the annotated videos and JSON. First-run download time is included in runtime.

## UI

```bash
streamlit run app.py
```

Upload a video, enter an object description, select a detection model, optionally adjust acquisition/retention confidence sliders or resolution/framerate limits, and click **Track Object**. The UI uses the same pipeline as the CLI.

## Tests and limitations

```bash
pytest -q
```

Unit tests do not load model weights. `--device auto` probes Apple MPS, falls back to CPU when unavailable, and restarts the full video on CPU if MPS inference fails. On the tested macOS environment, MPS is built into PyTorch but unavailable, so inference ran on CPU.

Open-vocabulary detections can fail. Similar objects can cause ID switches, and full occlusion can break a track. The last-seen frame is the last positive detection, not a prediction. Output preserves frame count, dimensions, and nominal FPS, using H.264 when available or MPEG-4 Part 2 (`mp4v`) otherwise. Review Ultralytics and model-weight license terms before distributing or commercializing the project.
