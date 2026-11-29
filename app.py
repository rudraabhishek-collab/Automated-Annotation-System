"""Polished Streamlit UI for the Automated Annotation System."""

from __future__ import annotations

import io
import os
import time
import tempfile
from pathlib import Path

import streamlit as st
from PIL import Image

from pipeline import run_pipeline

# Support Streamlit Community Cloud st.secrets transparently
try:
    if not os.environ.get("GEMINI_API_KEY") and "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

st.set_page_config(
    page_title="Automated Annotation System",
    page_icon="✏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle dark/slate modern styling compatible with Streamlit dark & light themes
st.markdown(
    """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1240px;
    }
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #1d3557 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.25rem;
        color: #f8fafc;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0 0 0.95rem 0;
    }
    .stage-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .stage-pill {
        background: rgba(59, 130, 246, 0.16);
        border: 1px solid rgba(96, 165, 250, 0.35);
        color: #e0f2fe;
        padding: 0.26rem 0.68rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .stage-arrow {
        color: #64748b;
        font-size: 0.85rem;
        font-weight: 700;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.75rem 1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="hero-card">
    <div class="hero-title">✏️ Automated Annotation System</div>
    <p class="hero-sub">
        Transform a static question slide and teacher narration audio into a synced, hand-annotated educational MP4.
    </p>
    <div class="stage-strip">
        <span class="stage-pill">1. Transcribe (Whisper)</span>
        <span class="stage-arrow">→</span>
        <span class="stage-pill">2. Analyze Slide (OCR + Free Space)</span>
        <span class="stage-arrow">→</span>
        <span class="stage-pill">3. Plan Script (Gemini / Fallback)</span>
        <span class="stage-arrow">→</span>
        <span class="stage-pill">4. Render Natural Ink</span>
        <span class="stage-arrow">→</span>
        <span class="stage-pill">5. Compose MP4 (FFmpeg)</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

sample_img = Path("samples/physics_question.png")
sample_aud = Path("samples/physics_narration.mp3")

with st.sidebar:
    st.markdown("### ⚙️ Pipeline Settings")

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    custom_key = st.text_input(
        "Gemini API Key (optional override)",
        value="",
        type="password",
        placeholder="Loaded from .env" if env_key else "Paste GEMINI_API_KEY...",
        help="Leave blank to use .env / environment variable, or paste a key for this session.",
    )
    if custom_key.strip():
        os.environ["GEMINI_API_KEY"] = custom_key.strip()

    has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
    if has_key:
        st.success("Gemini API active (LLM Planner + Vision)")
        force_fallback = st.checkbox("Force Rule-Based Fallback Planner", value=False)
        use_vision = st.checkbox("Use Gemini Vision Supplement", value=True)
    else:
        st.info("No GEMINI_API_KEY — deterministic Fallback active")
        force_fallback = True
        use_vision = False

    st.divider()
    whisper_model = st.selectbox(
        "Whisper Model",
        ["tiny", "base", "small"],
        index=1,
        help="base balances speed and accuracy; tiny is fastest on low-RAM machines.",
    )
    fps = st.selectbox("Video FPS", [24, 30], index=1)
    debug_mode = st.checkbox(
        "Debug Overlay (OCR + Free Space + Timeline)",
        value=False,
        help="Draws OCR box IDs, ranked free-space regions, and a live bottom timeline bar.",
    )
    use_cache = st.checkbox("Use Transcript & OCR Cache", value=True)

    st.divider()
    st.markdown("### 🧪 Quick Demo")
    c_s1, c_s2 = st.columns(2)
    if c_s1.button("Load Sample", use_container_width=True):
        st.session_state["use_sample_files"] = True
    if c_s2.button("Clear", use_container_width=True):
        st.session_state["use_sample_files"] = False
        st.session_state.pop("last_video", None)
        st.session_state.pop("last_summary", None)
        st.rerun()

# Input studio cards
col1, col2 = st.columns(2, gap="large")
with col1:
    with st.container(border=True):
        st.markdown("#### 🖼️ 1. Question Slide")
        uploaded_img = st.file_uploader(
            "Upload PNG or JPG slide with space for the solution",
            type=["png", "jpg", "jpeg"],
            label_visibility="collapsed",
        )
with col2:
    with st.container(border=True):
        st.markdown("#### 🎙️ 2. Teacher Narration")
        uploaded_aud = st.file_uploader(
            "Upload MP3, WAV, M4A, or OGG narration audio",
            type=["mp3", "wav", "m4a", "ogg"],
            label_visibility="collapsed",
        )

if uploaded_img is not None or uploaded_aud is not None:
    st.session_state["use_sample_files"] = False

active_sample = (
    st.session_state.get("use_sample_files", False)
    and uploaded_img is None
    and uploaded_aud is None
)

with col1:
    if active_sample and sample_img.exists():
        with Image.open(sample_img) as im:
            iw, ih = im.size
        st.image(str(sample_img), caption=f"Bundled Sample • {iw}×{ih}px", use_container_width=True)
    elif uploaded_img is not None:
        with Image.open(io.BytesIO(uploaded_img.getvalue())) as im:
            iw, ih = im.size
        st.image(uploaded_img, caption=f"{uploaded_img.name} • {iw}×{ih}px", use_container_width=True)
    else:
        st.caption("Accepted: PNG, JPG, JPEG — or click **Load Sample** in the sidebar.")

with col2:
    if active_sample and sample_aud.exists():
        st.audio(str(sample_aud))
        st.caption(f"Bundled Sample • {sample_aud.name} ({sample_aud.stat().st_size / 1024:.0f} KB)")
    elif uploaded_aud is not None:
        st.audio(uploaded_aud)
        st.caption(f"{uploaded_aud.name} ({len(uploaded_aud.getvalue()) / 1024:.0f} KB)")
    else:
        st.caption("Accepted: MP3, WAV, M4A, OGG (English, Hindi, or Hinglish auto-detected).")

can_run = (uploaded_img is not None and uploaded_aud is not None) or (
    active_sample and sample_img.exists() and sample_aud.exists()
)

st.write("")
run_col, _ = st.columns([1.2, 2.8])
with run_col:
    start_btn = st.button(
        "🚀 Generate Annotated Video",
        type="primary",
        disabled=not can_run,
        use_container_width=True,
    )

if start_btn:
    progress_bar = st.progress(0.0)
    status_box = st.empty()
    t0 = time.perf_counter()

    def _on_progress(msg: str, frac: float) -> None:
        elapsed = time.perf_counter() - t0
        progress_bar.progress(min(1.0, max(0.0, frac)))
        status_box.info(f"**{msg}** `({elapsed:.1f}s)`")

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

        suffix = "_debug" if debug_mode else ""
        out_mp4 = Path("outputs") / f"annotated_{img_path.stem}{suffix}.mp4"
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        script_json = Path("outputs") / f"annotated_{img_path.stem}{suffix}_script.json"

        try:
            res = run_pipeline(
                image_path=img_path,
                audio_path=aud_path,
                out_path=out_mp4,
                fps=fps,
                whisper_model=whisper_model,
                debug=debug_mode,
                use_cache=use_cache,
                use_vision=use_vision,
                force_fallback=force_fallback,
                script_out=script_json,
                progress_cb=_on_progress,
            )
            elapsed_total = time.perf_counter() - t0
            script_obj = res["script"]
            transcript_obj = res["transcript"]
            analysis_obj = res["analysis"]

            st.session_state["last_video"] = str(out_mp4)
            st.session_state["last_summary"] = {
                "planner_mode": res["planner_mode"],
                "audio_duration": res["audio_duration"],
                "video_duration": res["video_duration"],
                "event_count": res["event_count"],
                "ocr_count": res["ocr_count"],
                "free_region_count": res["free_region_count"],
                "elapsed_s": round(elapsed_total, 1),
                "language": f"{transcript_obj.language} ({transcript_obj.language_probability:.0%})",
                "events_table": [
                    {
                        "ID": ev.id,
                        "Window": f"{ev.t_start:.2f}s – {ev.t_end:.2f}s",
                        "Type": ev.type,
                        "Color": ev.color,
                        "Target / Content": ev.latex or ev.text or (f"box {ev.target_box_ids or ev.target_box_id}"),
                        "Reason": ev.reason or "",
                    }
                    for ev in script_obj.events
                ],
                "sentences": [
                    {
                        "Time": f"{s.start:.2f}s – {s.end:.2f}s",
                        "Clause": s.text,
                    }
                    for s in transcript_obj.sentences
                ],
                "free_regions": [
                    {
                        "Region": r.id,
                        "Rank": r.rank,
                        "BBox": f"({r.bbox.x1}, {r.bbox.y1}) → ({r.bbox.x2}, {r.bbox.y2})",
                        "Size": f"{r.bbox.width} × {r.bbox.height}",
                    }
                    for r in analysis_obj.free_regions
                ],
                "script_json": script_obj.model_dump_json(indent=2),
            }
            progress_bar.progress(1.0)
            status_box.success(f"Video generated in **{elapsed_total:.1f}s**!")
        except Exception as exc:
            status_box.error(f"Pipeline error: {exc}")

if "last_video" in st.session_state and Path(st.session_state["last_video"]).exists():
    vid_path = Path(st.session_state["last_video"])
    meta = st.session_state["last_summary"]

    st.divider()
    st.markdown("### 📽️ Output Studio")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Planner", str(meta["planner_mode"]).upper())
    m2.metric("Duration", f"{meta['video_duration']}s")
    m3.metric("Annotations", meta["event_count"])
    m4.metric("OCR / Regions", f"{meta['ocr_count']} / {meta['free_region_count']}")
    m5.metric("Render Time", f"{meta.get('elapsed_s', '-')}s")

    tab_vid, tab_tl, tab_tr, tab_json = st.tabs(
        ["🎬 Annotated Video", "⏱️ Annotation Timeline", "🎙️ Transcript & Regions", "{ } Script JSON"]
    )

    with tab_vid:
        st.video(str(vid_path))
        dl1, dl2, _ = st.columns([1, 1, 2])
        dl1.download_button(
            label="⬇️ Download MP4",
            data=vid_path.read_bytes(),
            file_name=vid_path.name,
            mime="video/mp4",
            use_container_width=True,
        )
        dl2.download_button(
            label="⬇️ Download Script JSON",
            data=meta["script_json"],
            file_name=f"{vid_path.stem}_script.json",
            mime="application/json",
            use_container_width=True,
        )

    with tab_tl:
        st.dataframe(meta["events_table"], use_container_width=True, hide_index=True)

    with tab_tr:
        st.caption(f"Detected Language: **{meta.get('language', 'auto')}**")
        t_col, r_col = st.columns([1.4, 1])
        with t_col:
            st.markdown("**Timestamped Clauses**")
            st.dataframe(meta["sentences"], use_container_width=True, hide_index=True)
        with r_col:
            st.markdown("**Ranked Free-Space Regions**")
            st.dataframe(meta["free_regions"], use_container_width=True, hide_index=True)

    with tab_json:
        st.code(meta["script_json"], language="json")
