# Automated Annotation System

End-to-end Python 3.11 pipeline that converts a static educational question slide and a teacher's audio narration into an MP4 video with natural, hand-drawn annotations (highlighter sweeps, underlines, circles, boxes, arrows, handwritten steps, and LaTeX equations) synchronized to the speaker's voice.

## Architecture

```text
Audio ──► [1. transcribe.py]    ──► Word & clause timestamps (faster-whisper + JSON cache)
Image ──► [2. analyze_image.py] ──► OCR boxes + ranked free-space rectangles (+ optional Gemini Vision)
Both  ──► [3. planner.py]       ──► Pydantic-validated AnnotationScript JSON (Gemini API + deterministic fallback)
Script──► [4. renderer.py]      ──► 30 fps RGBA strokes, handwriting, LaTeX & pen cursor
Frames──► [5. compose.py]       ──► H.264 + AAC MP4 synced to exact audio duration (FFmpeg)
```

## Project Structure

```text
├── app.py                   # Streamlit UI (upload/sample, progress bar, video preview, download)
├── pipeline.py              # CLI orchestrator across all 5 stages
├── stages/
│   ├── schemas.py           # Pydantic v2 models for transcript, image analysis & annotation script
│   ├── transcribe.py        # Stage 1: faster-whisper transcription + word timestamps + caching
│   ├── analyze_image.py     # Stage 2: EasyOCR (+ Tesseract fallback / Gemini Vision) + free-space solver
│   ├── planner.py           # Stage 3: Gemini structured planner + post-processor + rule-based fallback
│   ├── renderer.py          # Stage 4: Organic strokes, multiply highlights, handwriting, mathtext LaTeX
│   └── compose.py           # Stage 5: FFmpeg rawvideo pipe + audio muxing
├── assets/                  # Bundled handwriting fonts (Bradley Hand Bold.ttf, Chalkboard.ttc)
├── samples/                 # Sample question image, narration MP3, and generator script
├── tests/                   # Pytest unit & integration tests
├── ASSUMPTIONS.md           # Explicit engineering assumptions
├── NOTES.md                 # Design decisions, failures/fixes, and interview prep log
└── RECORDING_SCRIPT.md      # Screen-recording walkthrough script
```

## Setup (Python 3.11)

1. **Create and activate a Python 3.11 environment** (using `uv` or `python3.11 -m venv`):

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

*(Alternatively, with standard `venv`/`pip`: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.)*

2. **Optional — Enable Gemini LLM Planner & Vision**:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

If `GEMINI_API_KEY` is not set, Stage 3 automatically uses the deterministic rule-based fallback planner so the pipeline always succeeds offline.

3. **Optional — System Tesseract / FFmpeg**:
   - `imageio-ffmpeg` bundles a static `ffmpeg` binary automatically; system `ffmpeg` is used if present on `PATH`.
   - `EasyOCR` is used as the primary OCR engine; install system `tesseract` if you also want Tesseract fallback.

## Running the CLI

Generate the clean student-facing video:

```bash
python pipeline.py \
  --image samples/physics_question.png \
  --audio samples/physics_narration.mp3 \
  --out out.mp4
```

Generate a debug/explainability video (OCR boxes, free-space rectangles, and live event timeline):

```bash
python pipeline.py \
  --image samples/physics_question.png \
  --audio samples/physics_narration.mp3 \
  --out out_debug.mp4 \
  --debug \
  --script-out outputs/debug_script.json
```

Useful flags:
- `--fallback-only`: Force the rule-based fallback planner even if `GEMINI_API_KEY` is set.
- `--whisper-model tiny|base|small`: Select `faster-whisper` model size (default: `base`).
- `--no-cache`: Re-run transcription and OCR without reading JSON caches.

## Running the Streamlit App

```bash
streamlit run app.py
```

Inside the UI, click **Load Bundled Physics Sample** (in the sidebar) or upload your own PNG/JPG + MP3/WAV/M4A, toggle **Debug Overlay** if desired, and click **Generate Annotated Video**.

## Running Tests

```bash
pytest -v
```
