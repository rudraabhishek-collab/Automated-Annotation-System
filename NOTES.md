# Engineering Notes & Design Log

## 1. Tool Choices & Rationale

| Stage | Chosen Tool | Why Chosen Over Alternatives |
|---|---|---|
| **Stage 1: Transcription** | `faster-whisper` (`CTranslate2`, `int8`, `word_timestamps=True`, `language=None`) | 4x faster and much lighter memory footprint than PyTorch Whisper; native word-level timestamps; supports English, Hindi, and Hinglish auto-detection without a separate forced-alignment model like WhisperX's wav2vec2 dependency chain. |
| **Stage 2: OCR** | `EasyOCR` primary + `pytesseract` fallback + optional `Gemini Vision` | EasyOCR installs cleanly via pip on macOS Apple Silicon Python 3.11 without PaddlePaddle C++ build issues or external binary dependencies. Ink-projection splitting breaks wide multi-word EasyOCR detections into word-level boxes so highlights land on individual numbers/units (`4`, `5`, `rest`) rather than entire sentences. |
| **Stage 2: Free Space** | Background-polarity thresholding + morphological dilation + histogram largest-empty-rectangle solver | Runs in <5 ms on a downsampled binary grid, deterministically finds non-overlapping writable regions, and adapts to both light slides and dark chalkboards. |
| **Stage 3: Planner** | `google-genai` (`gemini-2.5-flash`) with Pydantic `response_schema` + retry loop + rule-based fallback | Structured JSON schema enforcement prevents malformed payloads; retry passes exact Pydantic `ValidationError` feedback back to the model; deterministic fallback guarantees zero-downtime demos without an API key. |
| **Stage 4: Renderer** | `OpenCV` + `Pillow` + `NumPy` + `matplotlib.mathtext` | Pure Python/C-extension rendering with zero headless browser (Playwright) or TeX Live startup overhead. `matplotlib.mathtext` renders crisp LaTeX equations (`\frac`, exponents, `\text{}`) to transparent RGBA bitmaps; persistent baked layers avoid re-drawing finished events each frame. |
| **Stage 5: Compose** | `ffmpeg` subprocess piped over `stdin` (`rawvideo rgb24` -> `libx264` + `aac`, `yuv420p`) via system `ffmpeg` or `imageio-ffmpeg` | Streaming raw frames over a pipe avoids writing 1,300+ temporary PNG files to disk, cuts I/O dramatically, and `-t <audio_duration>` guarantees exact audio-video duration parity. |
| **UI** | `Streamlit` | Minimal boilerplate for upload, sidebar settings, live progress bar, inline MP4 player, JSON inspector, and download button. |

---

## 2. Division of Responsibility: LLM vs. Deterministic Code

A core reliability principle of this pipeline is **never letting the LLM invent pixel geometry or violate timeline invariants**:

- **What the LLM decides (semantic & pedagogical)**:
  - Which printed words/numbers matter enough to highlight, underline, or circle (`target_box_id`).
  - Color semantics (`yellow` = given data, `red` = key target/emphasis/final answer, `blue` = working steps).
  - Concise written steps, LaTeX equations, and diagrams/arrows to draw, plus approximate pacing and lead-in times.
- **What deterministic code decides (geometric & temporal invariants)**:
  - **Exact coordinates for existing slide text**: `target_box_id` is resolved deterministically to the OCR box pixel coordinates; LLM-invented coordinates on printed text are ignored.
  - **Free-space placement & no-overlap guarantee**: `postprocess_script` clamps written/shape boxes inside detected `free_regions` and pushes overlapping boxes vertically down (or into a second column) with padding.
  - **Timeline safety**: Clamps `t_start`, `t_end` to `[0, audio_duration]`, enforces minimum readable durations, and prevents simultaneous chaotic strokes.

---

## 3. Naturalness Engineering (Stage 4)

To avoid a robotic "PowerPoint wipe" look:
1. **Ease-in-out kinematics**: Quintic smootherstep (`6u^5 - 15u^4 + 10u^3`) with subtle sinusoidal hand-cadence ripple so strokes accelerate gently and decelerate at corners/endpoints.
2. **Per-stroke jitter & pressure**: Dense polyline resampling + multi-frequency perpendicular sine wobble + tapered pressure-modulated stroke widths.
3. **Overshoot & multi-stroke pauses**: `circle` sweeps ~380° (20° closing overshoot); `box` and `arrow` draw in separate sub-strokes with brief pen-lift pauses between sides/barbs.
4. **Multiply-blended highlighter**: Uneven multi-sine top/bottom band edges with slanted chisel ends blended in multiply mode so black printed text stays crisp underneath.
5. **Active ink centroid cursor**: For `write_text` and `write_equation`, an organic slanted/wobbly frontier reveals ink while tracking the active column's alpha-weighted Y centroid, making the visible stylus nib bob naturally over ascenders, fractions, and exponents.

---

## 4. Real Failures Encountered & Fixes

1. **`ValueError: flush of closed file` in `stages/compose.py`**
   - *Symptom*: After piping all frames to `ffmpeg`, closing `proc.stdin` in `finally` before calling `proc.communicate()` caused Python 3.11's `subprocess.communicate()` to crash calling `self.stdin.flush()` on a closed pipe.
   - *Fix*: Set `proc.stdin = None` right after closing `proc.stdin` so `communicate()` only reads `stdout`/`stderr`.
2. **EasyOCR silent `ocr_count: 0` due to `~/.EasyOCR/user_network` permission error**
   - *Symptom*: `easyocr.Reader` defaulted `user_network_directory` to `~/.EasyOCR/user_network` (unwritable in restricted environments), throwing `PermissionError` inside a broad `except` block.
   - *Fix*: Passed workspace-local `user_network_directory` and `model_storage_directory` inside `.cache/easyocr`, and logged OCR fallback warnings explicitly.
3. **Small pocket inside Question Card ranked `R0` ahead of main workspace**
   - *Symptom*: Sorting free regions by `y1` before `area` caused a `448x176` blank gap on the right side of the question card to become `R0`, placing `E01` inside the question box.
   - *Fix*: Ranked `free_regions` primarily by `-area` so the `1824x672` workspace below the question is always `R0`.
4. **Long run-on TTS sentences hiding Step 2 (`t = 27s..43s`)**
   - *Symptom*: `faster-whisper` only placed periods every 15–18 seconds on synthesized speech, causing the fallback planner to pack too much text into early lines and stop before Step 2 (`s = ut + 1/2 at^2`, `s = 50 m`).
   - *Fix*: Split Whisper sentences at clause boundaries (commas + discourse markers when `>= 6–12` words), split `R0` into 2 clean teacher columns on `"Step 2"`, tightened red final-answer box width estimates, filtered low-confidence banner OCR noise (`|` misread as `1` at `conf=0.059`), and deduplicated repeated final equations.

---

## 5. Known Limitations & Future Improvements

- **Known limitations**:
  - Handwriting reveal uses a slanted/wobbly column frontier on rasterized TTF glyphs rather than true pen-order vector strokes; tall multi-line blocks reveal horizontally rather than line-by-line unless split into separate events.
  - Rule-based fallback equation parsing targets common English spoken math patterns (`equals`, `plus`, `squared`, `half`); complex Hinglish or multi-line calculus narration works substantially better with `GEMINI_API_KEY` enabled.
  - `matplotlib.mathtext` supports standard LaTeX math but not full LaTeX environments like `\begin{cases}` or TikZ diagrams.
- **With more time, I would improve**:
  1. **True glyph vector stroke ordering**: Extract glyph outlines via `fontTools`, skeletonize or trace medial axes, and animate actual pen trajectories letter-by-letter.
  2. **Audio prosody-aware pacing**: Pause animation briefly during actual speaker breaths/silence windows detected via RMS energy envelope.
  3. **Hardware-accelerated encoding & frame batching**: Use Apple Silicon `h264_videotoolbox` and render only the dirty ROI on active frames for 5x faster video export.
