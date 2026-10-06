"""Small local UI; all inference lives in object_tracker."""

from pathlib import Path
from uuid import uuid4

import streamlit as st

from object_tracker import run_tracking
from object_tracker.models import DEFAULT_MODEL, MODEL_OPTIONS


st.title("Open-Vocabulary Object Search")
upload = st.file_uploader("Upload Video", type=["mp4", "mov"])
query = st.text_input("Object to find", placeholder="e.g. person, excavator, safety helmet")
model = st.selectbox("Detection model", options=list(MODEL_OPTIONS),
                     index=list(MODEL_OPTIONS).index(DEFAULT_MODEL),
                     format_func=lambda checkpoint: MODEL_OPTIONS[checkpoint],
                     help="Larger YOLOE models can improve detection but take longer. "
                          "The 11s option uses a different text encoder. "
                          "The first use of a model downloads its weights.")

if st.button("Track Object", type="primary"):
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
                result, paths = run_tracking(source, query, checkpoint=model)
            st.video(str(paths["video"]))
            observed = result.frames_observed
            rate = 100 * observed / result.total_frames if result.total_frames else 0
            st.metric("Frames observed", f"{observed}/{result.total_frames}", f"{rate:.1f}%")
            st.caption(f"Model: {model} · Device: {result.device} · Runtime: {result.runtime_seconds:.1f} s")
            if observed:
                st.metric("Last seen", f"{result.last_seen_timestamp:.2f} s (frame {result.last_seen_frame})")
                st.image(str(paths["image"]), caption="Last observed frame")
                points = {"x": [o.centroid[0] for o in result.observations],
                          "y": [o.centroid[1] for o in result.observations]}
                st.subheader("Trajectory")
                st.scatter_chart(points, x="x", y="y")
            else:
                st.warning(f'No detections found for "{query}". Try a broader description or lower confidence.')
            st.download_button("Download tracking JSON", paths["json"].read_bytes(),
                               file_name=paths["json"].name, mime="application/json")
        except Exception as exc:
            st.error(f"Tracking failed: {exc}")
