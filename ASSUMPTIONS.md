# Assumptions

1. **Input Resolution & Output Video Size**:
   - The renderer outputs at the native resolution of the input question image (with even width/height enforced for `yuv420p` H.264 compatibility), or scales cleanly to `1920x1080` if requested (`--width`/`--height` or default auto-pad/fit when image is smaller/non-16:9). By default we preserve native size (rounded to even dimensions, e.g. `1920x1080` for our standard slide canvas) so OCR coordinates and free-space bounding boxes map 1:1 with zero distortion.
2. **Background Image Style**:
   - Educational slides typically have a light/white or off-white background with dark printed question text and blank margin/workspace below or beside the question. Free-space detection assumes the writable workspace has relatively uniform brightness near the background modal brightness (handles both white slides and dark-mode/chalkboard slides by comparing against detected background polarity).
3. **Audio & Language Support**:
   - Audio formats supported include `.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg` via PyAV (`faster-whisper` built-in decoder) and `ffmpeg`.
   - `faster-whisper` runs with `language=None` for automatic language detection (English, Hindi, Hinglish). On Devanagari/Hindi-English code-switched audio, `faster-whisper` outputs Romanized or Devanagari tokens; the rule-based fallback normalizes tokens and numbers cleanly, while Gemini handles Hinglish semantics naturally.
4. **OCR Grounding**:
   - `EasyOCR` is used as the primary OCR engine (pure pip install, works reliably on macOS Apple Silicon and Linux), with `pytesseract` as automatic fallback if `easyocr` is unavailable or yields no boxes. If `GEMINI_API_KEY` is present and `--vision` is enabled (default on when API key is set), Gemini Vision supplements OCR with missed equations/diagrams.
5. **Planner Grounding & Post-Processing**:
   - For `highlight`, `underline`, `circle`, and `box`, the LLM selects a `target_box_id` from the OCR box list; deterministic code maps `target_box_id` to exact pixel coordinates so the LLM cannot hallucinate misaligned boxes over printed text.
   - For `write_text`, `write_equation`, and `draw_shape`, the LLM places events inside ranked `free_regions`; the deterministic post-processor enforces top-to-bottom non-overlapping vertical stacking, clamps coordinates to image bounds, clamps timestamps to `[0, audio_duration]`, and enforces minimum readable event durations.
6. **LaTeX Equation Rendering**:
   - Equations are rendered locally via `matplotlib.mathtext` into crisp high-DPI transparent RGBA bitmaps (no external LaTeX/TeX Live or headless browser installation required), then progressively revealed with organic stroke-frontier tracking. Supported syntax covers standard math (`\frac`, `\sqrt`, `\Delta`, Greek letters, superscripts/subscripts, vectors `\vec{v}`, etc.).
7. **FFmpeg Packaging**:
   - The compose stage uses system `ffmpeg` on `PATH` if available, and automatically falls back to the static `ffmpeg` binary bundled by `imageio-ffmpeg` so local runs work immediately after `pip install -r requirements.txt`.
8. **Fallback Behavior Without `GEMINI_API_KEY`**:
   - When `GEMINI_API_KEY` is unset (or Gemini API fails/rate-limits), the pipeline automatically falls back to the deterministic rule-based planner without failing.
