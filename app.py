"""Streamlit UI for the Automated Annotation System."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import streamlit as st

from pipeline import run_pipeline

st.set_page_config(
    page_title="Automated Annotation System",
    page_icon="✏️",
    layout="wide",
)

st.title("✏️ Automated Annotation System")
st.caption("Upload a question slide and teacher narration audio to generate a hand-annotated educational MP4.")

with st.sidebar:
    st.header("Pipeline Settings")
    whisper_model = st.selectbox("Whisper Model", ["tiny", "base", "small"], index=1)
    fps = st.selectbox("Video FPS", [24, 30], index=1)
    debug_mode = st.checkbox("Debug Overlay (OCR + Free Space + Timeline)", value=False)
    use_cache = st.checkbox("Use Transcript & OCR Cache", value=True)
    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if has_key:
        st.success("GEMINI_API_KEY detected (LLM Planner active)")
        force_fallback = st.checkbox("Force Rule-Based Fallback Planner", value=False)
    else:
        st.info("No GEMINI_API_KEY set — using deterministic Fallback Planner")
        force_fallback = True

    use_sample = st.button("Load Bundled Physics Sample")

col1, col2 = st.columns(2)
with col1:
    uploaded_img = st.file_uploader("1. Question Image (PNG/JPG)", type=["png", "jpg", "jpeg"])
with col2:
    uploaded_aud = st.file_uploader("2. Teacher Narration (MP3/WAV/M4A)", type=["mp3", "wav", "m4a", "ogg"])

sample_img = Path("samples/physics_question.png")
sample_aud = Path("samples/physics_narration.mp3")

if use_sample:
    st.session_state["use_sample_files"] = True

active_sample = st.session_state.get("use_sample_files", False) and not (uploaded_img or uploaded_aud)

if active_sample and sample_img.exists() and sample_aud.exists():
    st.info(f"Using bundled sample: `{sample_img}` + `{sample_aud}`")
    col1.image(str(sample_img), caption="Sample Question Slide", use_container_width=True)
    col2.audio(str(sample_aud))
else:
    if uploaded_img is not None:
        col1.image(uploaded_img, caption="Uploaded Question Slide", use_container_width=True)
    if uploaded_aud is not None:
        col2.audio(uploaded_aud)

can_run = (uploaded_img is not None and uploaded_aud is not None) or (
    active_sample and sample_img.exists() and sample_aud.exists()
)

if st.button("🚀 Generate Annotated Video", type="primary", disabled=not can_run):
    progress_bar = st.progress(0.0)
    status_box = st.empty()

    def _on_progress(msg: str, frac: float) -> None:
        progress_bar.progress(min(1.0, max(0.0, frac)))
        status_box.info(msg)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        if active_sample:
            img_path = sample_img
            aud_path = sample_aud
        else:
            assert uploaded_img is not None and uploaded_aud is not None
            img_path = tmp / uploaded_img.name
            aud_path = tmp / uploaded_aud.name
            img_path.write_bytes(uploaded_img.getvalue())
            aud_path.write_bytes(uploaded_aud.getvalue())

        out_mp4 = Path("outputs") / f"annotated_{img_path.stem}.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        script_json = Path("outputs") / f"annotated_{img_path.stem}_script.json"

        try:
            res = run_pipeline(
                image_path=img_path,
                audio_path=aud_path,
                out_path=out_mp4,
                fps=fps,
                whisper_model=whisper_model,
                debug=debug_mode,
                use_cache=use_cache,
                force_fallback=force_fallback,
                script_out=script_json,
                progress_cb=_on_progress,
            )
            st.session_state["last_video"] = str(out_mp4)
            st.session_state["last_summary"] = {
                "planner_mode": res["planner_mode"],
                "audio_duration": res["audio_duration"],
                "video_duration": res["video_duration"],
                "event_count": res["event_count"],
                "ocr_count": res["ocr_count"],
                "free_region_count": res["free_region_count"],
                "script_json": res["script"].model_dump_json(indent=2),
            }
            status_box.success("Video generated successfully!")
        except Exception as exc:
            status_box.error(f"Pipeline error: {exc}")

if "last_video" in st.session_state and Path(st.session_state["last_video"]).exists():
    vid_path = Path(st.session_state["last_video"])
    meta = st.session_state["last_summary"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Planner", meta["planner_mode"])
    m2.metric("Duration", f"{meta['video_duration']}s")
    m3.metric("Annotations", meta["event_count"])
    m4.metric("OCR / Free Regions", f"{meta['ocr_count']} / {meta['free_region_count']}")

    st.video(str(vid_path))
    st.download_button(
        label="⬇️ Download Annotated MP4",
        data=vid_path.read_bytes(),
        file_name=vid_path.name,
        mime="video/mp4",
    )
    with st.expander("View Validated Annotation Script JSON"):
        st.code(meta["script_json"], language="json")
