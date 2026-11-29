# Screen-Recording Demo Script (`RECORDING_SCRIPT.md`)

**Target length**: ~2.5 to 3 minutes. Keep the tone crisp, confident, and engineering-focused.

---

## 0:00 – 0:25 | Problem & Architecture Overview
- **On screen**: Show the project folder in VS Code / terminal (`pipeline.py`, `stages/`, `app.py`).
- **Say**:
  > "Hi! This is the Automated Annotation System I built for Physics Wallah. Given a static question slide and a teacher's narration audio, it generates an MP4 where highlights, underlines, handwritten steps, and LaTeX equations animate in sync with the teacher's voice.
  > The pipeline has five clean stages: `transcribe` with faster-whisper word timestamps, `analyze_image` with EasyOCR and a maximal empty-rectangle free-space solver, `planner` using Gemini structured JSON with a deterministic post-processor and zero-API-key fallback, `renderer` at 30 fps for natural pen physics, and `compose` piping raw RGB frames to FFmpeg."

## 0:25 – 1:15 | Live Run in Streamlit UI
- **On screen**: Run `streamlit run app.py` in terminal (or switch to open browser tab at `http://localhost:8501`).
- **Click**:
  1. In the left sidebar, click **Load Bundled Physics Sample**.
  2. Point out the uploaded question image and audio preview.
  3. Click **🚀 Generate Annotated Video**.
- **Say**:
  > "Here in the Streamlit UI, I'll load the bundled kinematics sample and generate the video. While it runs, notice the progress bar stepping through all five stages—Stage 1 and 2 are cached to JSON so reruns are fast, and Stage 3 runs the Pydantic-validated planner."
- **Click** (once finished):
  4. Play the rendered `out.mp4` preview for ~15–20 seconds (especially around `8s–12s` where yellow highlights hit `4` and `5 seconds`, and `18s–38s` where Step 1 and Step 2 write in two clean columns).
  5. Expand **View Validated Annotation Script JSON** briefly to show `target_box_id` grounding and timestamps.

## 1:15 – 2:05 | Debug Mode & Grounding Explainability
- **On screen**: Switch to terminal and run (or play pre-rendered `out_debug.mp4`):
  ```bash
  python pipeline.py --image samples/physics_question.png --audio samples/physics_narration.mp3 --out out_debug.mp4 --debug
  ```
  Open `out_debug.mp4` or show an extracted debug frame (`outputs/inspect_v2/frame_3_32.0s.png`).
- **Say**:
  > "To make every decision explainable, I built a `--debug` overlay mode. Green boxes are EasyOCR detections with word-level ink-projection splitting—so highlights ground by `target_box_id` to exact words like `rest`, `4`, and `5 seconds` instead of letting the LLM hallucinate coordinates.
  > The blue `R0` box is our largest empty rectangle where written steps are stacked top-to-bottom in two columns with deterministic no-overlap enforcement. And at the bottom is the live timeline synced to the audio duration."

## 2:05 – 2:45 | Naturalness Details & Verification
- **On screen**: Briefly show `stages/renderer.py` and run `pytest -v` in terminal.
- **Say**:
  > "For naturalness, strokes use quintic ease-in-out timing, perpendicular hand jitter, variable pressure widths, closing overshoot on boxes and circles, multiply-blended marker highlights so printed text stays sharp, LaTeX via `matplotlib.mathtext`, and a stylus tip tracking active ink centroids.
  > Finally, our pytest suite verifies schema validation, timing bounds, grounding, and zero overlap across written steps. Thank you!"
