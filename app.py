"""Small local UI; all inference lives in object_tracker."""

from pathlib import Path
from uuid import uuid4

import streamlit as st

from object_tracker import DEFAULT_MODEL, MODEL_OPTIONS, run_tracking
from object_tracker.pipeline import DEFAULT_DETECT_INTERVAL, DEFAULT_MAX_FPS, DEFAULT_MAX_RES


st.title("Open-Vocabulary Object Search")

upload = st.file_uploader("Upload Video", type=["mp4", "mov"])
query = st.text_input("Object to find", placeholder="e.g. person, excavator, safety helmet")

col1, col2 = st.columns(2)

with col1:
    model = st.selectbox("Detection model", options=list(MODEL_OPTIONS),
                         index=list(MODEL_OPTIONS).index(DEFAULT_MODEL),
                         format_func=lambda checkpoint: MODEL_OPTIONS[checkpoint],
                         help="26s is the balanced default; 26n is faster but less capable.")
with col2:
    detect_interval = st.number_input("Detection interval (frames)", min_value=1, max_value=30, value=DEFAULT_DETECT_INTERVAL, step=1,
                                      help="Run full YOLOE segmentation every N frames. Intermediate frames use optical flow tracking.")

col3, col4 = st.columns(2)
with col3:
    max_fps = st.number_input("Max FPS cap", min_value=1.0, max_value=240.0, value=DEFAULT_MAX_FPS, step=1.0,
                              help="Cap output video framerate. Inputs with higher FPS are downsampled.")
with col4:
    max_res = st.number_input("Max resolution height (px)", min_value=240, max_value=2160, value=DEFAULT_MAX_RES, step=120,
                              help="Resize input video if height exceeds this value, preserving aspect ratio.")

col5, col6 = st.columns(2)
with col5:
    acquire_confidence = st.slider("Acquisition confidence", min_value=0.05, max_value=0.95, value=0.25, step=0.01,
                           help="Confidence required to initially acquire targets.")
with col6:
    maintain_confidence = st.slider("Retention confidence", min_value=0.01, max_value=0.50, value=0.10, step=0.01,
                                    help="Confidence threshold to maintain the target once locked.")

ensemble = st.checkbox("Prompt ensembling", value=True,
                       help="Averages detection-oriented prompt templates at load time to boost confidence on fine-grained descriptions, with base COCO categories automatically preserved.")
track_all = st.checkbox("Track all matching objects", value=False,
                        help="Assign an ID to each detected instance. This mode runs detection on every frame.")

if st.button("Track Object", type="primary"):
    st.session_state.pop("tracking_run", None)
    if upload is None:
        st.error("Upload an MP4 or MOV video first.")
    elif not query.strip():
        st.error("Enter an object description.")
    else:
        source = Path("data/input") / f"upload_{uuid4().hex[:8]}{Path(upload.name).suffix.lower()}"
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(upload.getbuffer())
        
        try:
            with st.spinner("Segmenting and tracking video locally…"):
                result, paths = run_tracking(source, query, checkpoint=model,
                                             acquire_confidence=float(acquire_confidence),
                                             maintain_confidence=float(maintain_confidence),
                                             max_fps=float(max_fps), max_res=int(max_res),
                                             detect_interval=int(detect_interval),
                                             ensemble=bool(ensemble), track_all=bool(track_all))
            st.session_state["tracking_run"] = (result, paths, model)
        
        except Exception as exc:
            st.error(f"Tracking failed: {exc}")

if "tracking_run" in st.session_state:
    result, paths, used_model = st.session_state["tracking_run"]
    st.video(str(paths["video"]))
    observed = result.frames_observed
    rate = 100 * observed / result.total_frames if result.total_frames else 0
    st.metric("Frames tracked", f"{observed}/{result.total_frames}", f"{rate:.1f}%")
    st.caption(f"Confirmed: {result.frames_confirmed} · Estimated: {result.frames_estimated} · "
               f"Model: {used_model} · Device: {result.device} · FPS: {result.fps:.1f} · "
               f"Runtime: {result.runtime_seconds:.1f} s")

    observations = result.observations
    if result.mode == "all" and result.tracks:
        selected_id = st.selectbox("Show trajectory for track ID", sorted(result.tracks, key=int))
        observations = result.tracks[selected_id]

    if result.last_seen_frame is not None:
        if result.mode == "all":
            last = observations[-1]
            st.metric(f"Last sighting of ID {selected_id}",
                      f"{last.timestamp_seconds:.2f} s (frame {last.frame_index})")
            st.image(str(paths["image"]), caption="Last frame with any matching object")
        else:
            st.metric("Last detector sighting", f"{result.last_seen_timestamp:.2f} s (frame {result.last_seen_frame})")
            st.image(str(paths["image"]), caption="Last detector-confirmed frame")
        if observations:
            points = {"x": [o.centroid[0] for o in observations],
                      "y": [o.centroid[1] for o in observations]}
            st.subheader("Trajectory")
            st.scatter_chart(points, x="x", y="y")
    else:
        st.warning(f'No detections found for "{result.query}". Try a broader description or lower confidence.')

    st.download_button("Download tracking JSON", paths["json"].read_bytes(),
                       file_name=paths["json"].name, mime="application/json")
