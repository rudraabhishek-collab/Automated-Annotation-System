# Automated Annotation System — Build Plan

## Goal
Build an end-to-end local Python 3.11 pipeline that turns `(static question image, teacher narration audio)` into a natural-looking annotated MP4 video where highlights, underlines, circles, boxes, arrows, diagrams, handwritten steps, and LaTeX equations appear in sync with the teacher's voice.

## Architecture & Modules
```
Audio  ──► [1. stages/transcribe.py]    ──► word & sentence timestamps (cached JSON)
Image  ──► [2. stages/analyze_image.py] ──► OCR boxes + ranked free-space rectangles (+ optional Gemini Vision)
Both   ──► [3. stages/planner.py]       ──► Pydantic-validated AnnotationScript JSON (Gemini API + rule-based fallback)
Script ──► [4. stages/renderer.py]      ──► 30fps RGBA annotation frames (organic jitter, pressure, ease-in-out, pen tip)
Frames ──► [5. stages/compose.py]       ──► H.264 + AAC MP4 synced to exact audio duration
```

Top-level entry points & docs:
- `pipeline.py` — CLI orchestrator (`python pipeline.py --image q.png --audio a.mp3 --out out.mp4 [--debug]`)
- `app.py` — Streamlit web UI (upload, options, progress bar, video preview, download)
- `stages/schemas.py` — Pydantic v2 models for transcript, image analysis, and annotation events
- `assets/` — bundled handwriting TTF font(s)
- `samples/` — synthetic (or user-provided) physics question image + narration audio
- `tests/` — schema validation, timing bounds, and no-overlap verification tests
- `ASSUMPTIONS.md`, `NOTES.md`, `RECORDING_SCRIPT.md`, `README.md`, `requirements.txt`

## Milestones (Build Order)
1. **Environment & MVP Skeleton**: Python 3.11 venv, dependencies, `schemas.py`, `transcribe.py`, `compose.py`, minimal `renderer.py` (3 hardcoded highlights) + synthetic sample physics question & TTS audio to prove audio-video sync end-to-end.
2. **Stage 2 (Image Analysis)**: EasyOCR + Tesseract fallback, morphological binarization + largest empty rectangles for ranked free-space regions, optional Gemini Vision merge for diagrams/equations.
3. **Stage 3 (Planner)**: Gemini structured JSON planner with validation/retry loop, deterministic post-processor (bounds clamping, overlap resolution, time sync clamping), and rule-based fallback planner (works with no `GEMINI_API_KEY`).
4. **Stage 4 (Natural Renderer)**: Organic marker multiply-blend highlights, wobbly pressure-varied underlines/circles/boxes/arrows/shapes, handwriting font reveal + Matplotlib `mathtext` LaTeX equation reveal, ease-in-out kinematics, pen/marker tip cursor, inter-stroke pauses, and `--debug` overlay mode.
5. **Streamlit UI & Testing**: `app.py`, unit/integration tests (`pytest`), iterative visual inspection of rendered frames on `samples/`, polish fixes, and complete `NOTES.md`, `ASSUMPTIONS.md`, `README.md`, `RECORDING_SCRIPT.md`.
