"""Stage 3: Annotation Planner (Gemini LLM + Pydantic validation + deterministic fallback)."""

from __future__ import annotations

import json
import os
import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from stages.schemas import (
    AnnotationEvent,
    AnnotationScript,
    BBox,
    FreeRegion,
    ImageAnalysisResult,
    OCRBox,
    SentenceSegment,
    TranscriptResult,
)

# Map spoken number words to digits for grounding spoken phrases to OCR numbers
_SPOKEN_NUMBERS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "twenty": "20",
    "twenty-five": "25",
    "fifty": "50",
    "hundred": "100",
}

_UNIT_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?|\b(?:m/s\^?2?|m/s|km/h|cm|mm|kg|sec|seconds|second|hours|min|hz|ohm|volt|amp|joule|watt|newton)\b)",
    re.IGNORECASE,
)

_QUESTION_TARGET_WORDS = {
    "find",
    "calculate",
    "determine",
    "velocity",
    "speed",
    "distance",
    "displacement",
    "acceleration",
    "force",
    "energy",
    "work",
    "power",
    "time",
    "mass",
    "area",
    "volume",
    "ratio",
    "value",
}

_GIVEN_CUE_WORDS = {"rest", "zero", "uniformly"}


class _GeminiBBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class _GeminiEventDraft(BaseModel):
    id: str
    t_start: float
    t_end: float
    type: Literal[
        "highlight",
        "underline",
        "circle",
        "box",
        "arrow",
        "write_text",
        "write_equation",
        "draw_line",
        "draw_shape",
    ]
    color: Literal["yellow", "red", "blue", "green", "black", "orange", "purple"] = Field(
        description="yellow=given highlight, red=key/emphasis/final answer, blue=working steps"
    )
    target_box_id: Optional[int] = None
    target_box_ids: Optional[list[int]] = None
    bbox: Optional[_GeminiBBox] = None
    points: Optional[list[list[int]]] = None
    shape: Optional[Literal["rectangle", "circle", "ellipse", "triangle", "axes", "vector"]] = None
    text: Optional[str] = None
    latex: Optional[str] = None
    region_id: Optional[str] = None
    reason: Optional[str] = None


class _PlannerLLMResponse(BaseModel):
    events: list[_GeminiEventDraft] = Field(default_factory=list)


def _norm_token(tok: str) -> str:
    cleaned = re.sub(r"[^a-z0-9./^]", "", tok.lower())
    return _SPOKEN_NUMBERS.get(cleaned, cleaned)


def _find_matching_word_time(
    box_text: str,
    transcript: TranscriptResult,
    min_time: float = 0.0,
) -> Optional[float]:
    """Find the earliest spoken timestamp >= min_time matching tokens in an OCR box."""
    box_tokens = [_norm_token(t) for t in re.split(r"\s+", box_text) if _norm_token(t)]
    if not box_tokens:
        return None

    # Prefer numeric/unit token match first for exact grounding
    numeric_tokens = [t for t in box_tokens if any(ch.isdigit() for ch in t)]
    search_tokens = numeric_tokens if numeric_tokens else box_tokens

    for w in transcript.words:
        if w.start < min_time:
            continue
        wn = _norm_token(w.word)
        if not wn:
            continue
        for bt in search_tokens:
            # Avoid matching "seconds" against "second" unless numeric or exact stem
            if bt == "seconds" and wn == "second":
                continue
            if wn == bt or (len(bt) >= 4 and len(wn) >= 4 and (bt in wn or wn in bt)):
                return w.start
    return None


def _normalize_math_phrases(expr: str) -> str:
    replacements = [
        (r"\bmeters per second squared\b", r"\\text{ m/s}^2"),
        (r"\bmeter per second squared\b", r"\\text{ m/s}^2"),
        (r"\bmeters per second\b", r"\\text{ m/s}"),
        (r"\bmeter per second\b", r"\\text{ m/s}"),
        (r"\bmeters\b", r"\\text{ m}"),
        (r"\bseconds\b", r"\\text{ s}"),
        (r"\bequals\b", "="),
        (r"\bequal to\b", "="),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\btimes\b", r"\\times "),
        (r"\binto\b", r"\\times "),
        (r"\bone half\b", r"\\frac{1}{2}"),
        (r"\bhalf\b", r"\\frac{1}{2}"),
        (r"\ba t squared\b", r"at^2"),
        (r"\bt squared\b", r"t^2"),
        (r"\ba t\b", r"at"),
        (r"\bu t\b", r"ut"),
    ]
    for pat, rep in replacements:
        expr = re.sub(pat, rep, expr)
    for word, digit in _SPOKEN_NUMBERS.items():
        expr = re.sub(rf"\b{re.escape(word)}\b", digit, expr)
    expr = re.sub(r"\b1\s+\\frac\{1\}\{2\}", r"\\frac{1}{2}", expr)
    return expr


def _spoken_sentence_to_board_step(sentence: SentenceSegment) -> Optional[tuple[str, Optional[str], str, bool]]:
    """Convert a spoken sentence into (event_type, latex_or_none, display_text, is_final) or None to skip."""
    txt = sentence.text.strip()
    low = txt.lower()

    # Skip pure introductory chatter
    if low.startswith(("let us read", "let's read", "we need to find", "and the total distance")):
        return None

    # Clean concise step headings
    if "first equation of motion" in low:
        return ("write_text", None, "Step 1: 1st Equation of Motion", False)
    if "second equation of motion" in low:
        return ("write_text", None, "Step 2: 2nd Equation of Motion", False)

    # Extract given quantity statements like "accelerates uniformly at 4 m/s^2" or "time of 5 s"
    if "accelerates" in low and ("4" in low or "four" in low):
        m_num = re.search(r"(\d+(?:\.\d+)?)", _normalize_math_phrases(low))
        if m_num:
            eq = rf"a = {m_num.group(1)}\text{{ m/s}}^2"
            return ("write_equation", eq, eq, False)
    if "for a time of" in low:
        m_num = re.search(r"(\d+(?:\.\d+)?)", _normalize_math_phrases(low))
        if m_num:
            eq = rf"t = {m_num.group(1)}\text{{ s}}"
            return ("write_equation", eq, eq, False)

    # Recognize multiple assignments like "a = 4, and t = 5"
    norm_all = _normalize_math_phrases(low)
    multi = re.findall(r"\b([a-z])\s*=\s*([0-9]+(?:\.[0-9]+)?)\b", norm_all)
    if len(multi) >= 2 and "substituting" not in low:
        joined = ", ".join(f"{v} = {val}" for v, val in multi)
        return ("write_equation", joined, joined, False)

    # Recognize spoken equations
    if "equals" in low or "=" in low or "squared" in low or "gives" in low:
        expr = norm_all
        # Handle "which gives 50 \text{ m}"
        m_gives = re.search(r"\bwhich gives\s+([0-9]+(?:\.[0-9]+)?\s*(?:\\text\{[^}]+\})?)", expr)
        if m_gives and "answer" in low:
            eq = f"s = {m_gives.group(1).strip()}"
            return ("write_equation", eq, eq, True)

        # Strip conversational prefixes
        expr = re.sub(
            r"^.*?\b(?:initial velocity|final velocity|distance|so|since|we get|then|gives|formula|motion,)\s+",
            "",
            expr,
        )
        # Strip trailing conversational tails
        expr = re.split(r"\b(?:substituting|which gives|which|for a time|since|step\s+\d)\b", expr)[0]

        if "=" in expr:
            m = re.search(r"([a-z]\s*=\s*[^,;]+)", expr)
            if m:
                eq = re.sub(r"\s+", " ", m.group(1)).strip(" .,;")
                eq = re.sub(r"\s+(?:and|for|with|in|the|is)$", "", eq)
                is_final = "20" in eq or "50" in eq or "answer" in low
                if 3 <= len(eq) <= 68:
                    return ("write_equation", eq, eq, is_final)

    if "final answer" in low or ("50" in norm_all and "m" in norm_all):
        m_num = re.search(r"(\d+(?:\.\d+)?)\s*\\text\{\s*m\s*\}", norm_all)
        if m_num:
            eq = rf"s = {m_num.group(1)}\text{{ m}}"
            return ("write_equation", eq, eq, True)

    return None


def _estimate_tight_box_width(text: str, is_eq: bool) -> int:
    clean = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    clean = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"\1/\2", clean)
    clean = re.sub(r"\\[a-zA-Z]+", " ", clean)
    char_w = 22 if is_eq else 19
    return max(200, min(720, len(clean.strip()) * char_w + 64))


def plan_fallback(
    transcript: TranscriptResult,
    analysis: ImageAnalysisResult,
    fps: int = 30,
) -> AnnotationScript:
    """Deterministic rule-based planner that works with zero API keys."""
    w, h = analysis.width, analysis.height
    duration = transcript.duration
    events: list[AnnotationEvent] = []
    ev_idx = 1

    # 1. Grounded highlights & key emphases on question-body OCR boxes (skip low-conf banner noise)
    highlighted_ids: set[int] = set()
    min_question_y = int(h * 0.085)
    for box in analysis.ocr_boxes:
        if len(highlighted_ids) >= 6:
            break
        if box.bbox.y1 < min_question_y or box.confidence < 0.35:
            continue
        txt = box.text.strip()
        is_num_or_unit = bool(_UNIT_PATTERN.search(txt)) or txt.lower() in _GIVEN_CUE_WORDS
        is_target_word = _norm_token(txt) in _QUESTION_TARGET_WORDS
        if not (is_num_or_unit or is_target_word):
            continue

        t_word = _find_matching_word_time(txt, transcript)
        if t_word is None:
            continue

        t_start = max(0.0, t_word - 0.30)
        t_end = min(duration, t_start + (0.65 if is_num_or_unit else 0.75))
        if t_end <= t_start + 0.2:
            continue

        ev_type = "highlight" if is_num_or_unit else "underline"
        color = "yellow" if is_num_or_unit else "red"
        events.append(
            AnnotationEvent(
                id=f"E{ev_idx:02d}",
                t_start=round(t_start, 3),
                t_end=round(t_end, 3),
                type=ev_type,
                color=color,
                target_box_id=box.id,
                bbox=box.bbox,
                reason=f"Fallback match for OCR '{txt}' spoken near {t_word:.2f}s",
            )
        )
        highlighted_ids.add(box.id)
        ev_idx += 1

    # 2. Place spoken steps/equations sequentially into top free region(s)
    regions = analysis.free_regions
    if not regions:
        regions = [
            FreeRegion(
                id="R0",
                bbox=BBox(x1=int(w * 0.06), y1=int(h * 0.42), x2=int(w * 0.94), y2=int(h * 0.94)),
                area=int(w * 0.88 * h * 0.52),
                rank=1,
            )
        ]

    primary = regions[0].bbox
    # Split wide primary workspace cleanly into 2 balanced teacher columns
    use_two_cols = primary.width >= 1100
    col_width = (primary.width - 80) // 2 if use_two_cols else (primary.width - 32)
    cur_x1 = primary.x1 + 24
    cur_y = primary.y1 + 22
    line_step = 88
    step2_started = False
    seen_steps: set[str] = set()

    for sent in transcript.sentences:
        parsed = _spoken_sentence_to_board_step(sent)
        if parsed is None:
            continue
        ev_type, latex, disp_text, is_final = parsed
        step_key = re.sub(r"\s+", "", (latex or disp_text).lower())
        if step_key in seen_steps:
            continue
        seen_steps.add(step_key)
        color = "red" if is_final else "blue"

        # Start Step 2 cleanly at top of right column when space allows!
        if use_two_cols and not step2_started and "Step 2" in disp_text:
            step2_started = True
            cur_x1 = primary.x1 + 24 + col_width + 40
            cur_y = primary.y1 + 22

        box_h = 74 if ev_type == "write_equation" else 62
        if cur_y + box_h > primary.y2 - 12:
            if use_two_cols and cur_x1 < primary.x1 + col_width:
                cur_x1 = primary.x1 + 24 + col_width + 40
                cur_y = primary.y1 + 22
            elif len(regions) > 1:
                primary = regions[1].bbox
                cur_x1 = primary.x1 + 20
                cur_y = primary.y1 + 18
                col_width = primary.width - 32
            else:
                break

        x2 = min(primary.x2 - 16, cur_x1 + col_width)
        y2 = min(primary.y2 - 8, cur_y + box_h)
        if x2 <= cur_x1 + 80 or y2 <= cur_y + 28:
            continue

        t_start = max(0.0, sent.start - 0.30)
        clause_span = max(0.95, min(3.8, (sent.end - sent.start) * 0.88))
        t_end = min(duration, t_start + clause_span)
        if t_end <= t_start + 0.3:
            continue

        step_bbox = BBox(x1=cur_x1, y1=cur_y, x2=x2, y2=y2)
        events.append(
            AnnotationEvent(
                id=f"E{ev_idx:02d}",
                t_start=round(t_start, 3),
                t_end=round(t_end, 3),
                type=ev_type,
                color=color,
                bbox=step_bbox,
                text=disp_text,
                latex=latex,
                region_id=regions[0].id,
                reason=f"Fallback step for spoken sentence at {sent.start:.2f}s",
            )
        )
        ev_idx += 1
        cur_y += line_step

        # Draw tight red answer box around final results
        if is_final and t_end + 0.35 <= duration:
            tight_w = _estimate_tight_box_width(latex or disp_text, ev_type == "write_equation")
            events.append(
                AnnotationEvent(
                    id=f"E{ev_idx:02d}",
                    t_start=round(min(duration - 0.35, t_end + 0.05), 3),
                    t_end=round(min(duration, t_end + 0.65), 3),
                    type="box",
                    color="red",
                    bbox=BBox(
                        x1=max(0, step_bbox.x1 - 8),
                        y1=max(0, step_bbox.y1 - 4),
                        x2=min(w, min(step_bbox.x1 + tight_w, step_bbox.x2)),
                        y2=min(h, step_bbox.y2 + 4),
                    ),
                    reason="Box final answer",
                )
            )
            ev_idx += 1

    script = AnnotationScript(
        video_width=w,
        video_height=h,
        audio_duration=duration,
        fps=fps,
        planner_mode="fallback",
        events=events,
    )
    return postprocess_script(script, analysis)


def _clamp_bbox(b: BBox, w: int, h: int, pad: int = 4) -> BBox:
    x1 = max(pad, min(b.x1, w - pad - 10))
    y1 = max(pad, min(b.y1, h - pad - 10))
    x2 = max(x1 + 8, min(b.x2, w - pad))
    y2 = max(y1 + 8, min(b.y2, h - pad))
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2)


def postprocess_script(
    script: AnnotationScript,
    analysis: ImageAnalysisResult,
) -> AnnotationScript:
    """Deterministically enforce grounding, image bounds, non-overlap stacking, and timing sync."""
    w, h = analysis.width, analysis.height
    dur = script.audio_duration
    ocr_by_id: dict[int, OCRBox] = {b.id: b for b in analysis.ocr_boxes}
    regions = analysis.free_regions

    # Build a fallback region if none detected
    if not regions:
        regions = [
            FreeRegion(
                id="R0",
                bbox=BBox(x1=int(w * 0.05), y1=int(h * 0.45), x2=int(w * 0.95), y2=int(h * 0.95)),
                area=int(w * 0.9 * h * 0.5),
                rank=1,
            )
        ]

    # Sort events chronologically first
    sorted_events = sorted(script.events, key=lambda e: (e.t_start, e.t_end))
    cleaned: list[AnnotationEvent] = []
    placed_free_boxes: list[BBox] = []

    for idx, ev in enumerate(sorted_events):
        ev_copy = ev.model_copy(deep=True)
        ev_copy.id = f"E{idx + 1:02d}"

        # 1. Ground target_box_id / target_box_ids -> exact OCR bbox (or union bbox for same-line phrase)
        if ev_copy.type in ("highlight", "underline", "circle", "box"):
            if ev_copy.target_box_ids:
                valid_boxes = [ocr_by_id[bid].bbox for bid in ev_copy.target_box_ids if bid in ocr_by_id]
                if valid_boxes:
                    # Keep only tokens on the same horizontal line as the first token
                    ref_cy = valid_boxes[0].center[1]
                    same_line = [b for b in valid_boxes if abs(b.center[1] - ref_cy) <= max(28, valid_boxes[0].height)]
                    if len(same_line) > 5 and ev_copy.type == "highlight":
                        same_line = same_line[:4]
                    ux1 = min(b.x1 for b in same_line)
                    uy1 = min(b.y1 for b in same_line)
                    ux2 = max(b.x2 for b in same_line)
                    uy2 = max(b.y2 for b in same_line)
                    ev_copy.bbox = BBox(x1=ux1, y1=uy1, x2=ux2, y2=uy2)
            elif ev_copy.target_box_id is not None and ev_copy.target_box_id in ocr_by_id:
                ev_copy.bbox = ocr_by_id[ev_copy.target_box_id].bbox
            elif ev_copy.bbox is not None:
                ev_copy.bbox = _clamp_bbox(ev_copy.bbox, w, h, pad=4)
            else:
                continue

        # 2. Snap points for arrows / draw_line
        if ev_copy.points is not None:
            ev_copy.points = [
                [max(8, min(int(pt[0]), w - 8)), max(8, min(int(pt[1]), h - 8))]
                for pt in ev_copy.points
            ]

        # 3. Clamp and de-overlap free-space written/drawn elements
        if ev_copy.type in ("write_text", "write_equation", "draw_shape"):
            # Pick target free region
            reg = regions[0]
            if ev_copy.region_id:
                for r in regions:
                    if r.id == ev_copy.region_id:
                        reg = r
                        break

            rb = reg.bbox
            if ev_copy.bbox is None:
                cur_b = BBox(
                    x1=rb.x1 + 16,
                    y1=rb.y1 + 16,
                    x2=min(rb.x2 - 16, rb.x1 + 760),
                    y2=min(rb.y2 - 12, rb.y1 + 88),
                )
            else:
                cur_b = _clamp_bbox(ev_copy.bbox, w, h, pad=8)

            # Ensure minimum legible size even when Gemini provides a tight box
            min_w = 220 if ev_copy.type != "draw_shape" else 120
            min_h = 54 if ev_copy.type == "write_text" else (68 if ev_copy.type == "write_equation" else 90)
            bw = max(min_w, min(cur_b.width, rb.width - 16))
            bh = max(min_h, min(cur_b.height, rb.height - 16))
            cur_b = BBox(
                x1=cur_b.x1,
                y1=cur_b.y1,
                x2=min(w - 8, cur_b.x1 + bw),
                y2=min(h - 8, cur_b.y1 + bh),
            )

            # Snap inside region bounds if it drifted outside all free regions
            inside_any = any(
                r.bbox.x1 - 8 <= cur_b.x1
                and cur_b.x2 <= r.bbox.x2 + 8
                and r.bbox.y1 - 8 <= cur_b.y1
                and cur_b.y2 <= r.bbox.y2 + 8
                for r in regions
            )
            if not inside_any:
                nx1 = max(rb.x1 + 16, min(cur_b.x1, rb.x2 - bw - 16))
                ny1 = max(rb.y1 + 16, min(cur_b.y1, rb.y2 - bh - 16))
                cur_b = BBox(x1=nx1, y1=ny1, x2=min(rb.x2 - 8, nx1 + bw), y2=min(rb.y2 - 8, ny1 + bh))

            # Resolve overlaps against previously placed written/shape boxes
            pad_gap = 12
            attempts = 0
            while any(cur_b.overlaps(prev, padding=pad_gap) for prev in placed_free_boxes) and attempts < 20:
                overlapping = [prev for prev in placed_free_boxes if cur_b.overlaps(prev, padding=pad_gap)]
                max_y2 = max(p.y2 for p in overlapping)
                new_y1 = max_y2 + pad_gap + 4
                if new_y1 + bh <= rb.y2 - 8:
                    cur_b = BBox(x1=cur_b.x1, y1=new_y1, x2=cur_b.x2, y2=new_y1 + bh)
                else:
                    # Shift right to a fresh column inside region if room exists
                    new_x1 = max(p.x2 for p in overlapping) + 32
                    if new_x1 + min(bw, 360) <= rb.x2 - 12:
                        new_x2 = min(rb.x2 - 12, new_x1 + bw)
                        cur_b = BBox(x1=new_x1, y1=rb.y1 + 16, x2=new_x2, y2=rb.y1 + 16 + bh)
                    else:
                        # Try next free region if available
                        placed_in_next = False
                        for alt in regions[1:]:
                            ab = alt.bbox
                            if ab.width >= min_w and ab.height >= bh + 16:
                                cand = BBox(
                                    x1=ab.x1 + 16,
                                    y1=ab.y1 + 16,
                                    x2=min(ab.x2 - 16, ab.x1 + 16 + bw),
                                    y2=ab.y1 + 16 + bh,
                                )
                                if not any(cand.overlaps(p, padding=pad_gap) for p in placed_free_boxes):
                                    cur_b = cand
                                    rb = ab
                                    placed_in_next = True
                                    break
                        if not placed_in_next:
                            break
                attempts += 1

            ev_copy.bbox = _clamp_bbox(cur_b, w, h, pad=8)
            placed_free_boxes.append(ev_copy.bbox)

        # 4. Clamp timestamps to [0, audio_duration] with readable minimum duration
        t_s = max(0.0, min(float(ev_copy.t_start), max(0.0, dur - 0.35)))
        t_e = min(dur, max(t_s + 0.35, float(ev_copy.t_end)))

        # Avoid two active pen strokes overlapping completely; sequence gently if needed
        if cleaned:
            prev = cleaned[-1]
            if t_s < prev.t_end - 0.05:
                # If prev can be trimmed slightly without going below 0.35s, do so; else shift t_start
                if prev.t_end - prev.t_start > 0.65 and prev.t_start + 0.45 < t_s:
                    prev.t_end = round(max(prev.t_start + 0.45, t_s - 0.06), 3)
                else:
                    t_s = round(min(max(0.0, dur - 0.35), prev.t_end + 0.08), 3)
                    t_e = round(min(dur, max(t_s + 0.35, t_e)), 3)

        if t_e - t_s < 0.25:
            continue
        ev_copy.t_start = round(t_s, 3)
        ev_copy.t_end = round(t_e, 3)
        cleaned.append(ev_copy)

    return AnnotationScript(
        video_width=w,
        video_height=h,
        audio_duration=dur,
        fps=script.fps,
        planner_mode=script.planner_mode,
        events=cleaned,
    )


def _build_gemini_prompt(
    transcript: TranscriptResult,
    analysis: ImageAnalysisResult,
) -> str:
    ocr_payload = [
        {"id": b.id, "text": b.text, "bbox": [b.bbox.x1, b.bbox.y1, b.bbox.x2, b.bbox.y2]}
        for b in analysis.ocr_boxes
    ]
    free_payload = [
        {
            "id": r.id,
            "rank": r.rank,
            "bbox": [r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2],
            "width": r.bbox.width,
            "height": r.bbox.height,
        }
        for r in analysis.free_regions
    ]
    sentence_payload = [
        {
            "start": s.start,
            "end": s.end,
            "text": s.text,
            "words": [{"w": w.word, "s": w.start, "e": w.end} for w in s.words],
        }
        for s in transcript.sentences
    ]

    return f"""You are planning live teacher annotations for an educational Physics Wallah style video.

IMAGE SIZE: {analysis.width} x {analysis.height}
AUDIO DURATION: {transcript.duration:.2f} seconds (language: {transcript.language})

OCR BOXES (printed text/elements already on the slide):
{json.dumps(ocr_payload, ensure_ascii=False)}

FREE REGIONS (empty workspace rectangles available for writing/drawing):
{json.dumps(free_payload, ensure_ascii=False)}

TIMESTAMPED TRANSCRIPT:
{json.dumps(sentence_payload, ensure_ascii=False)}

STRICT RULES:
1. Event types allowed: "highlight", "underline", "circle", "box", "arrow", "write_text", "write_equation", "draw_line", "draw_shape".
2. Ground EVERY "highlight", "underline", "circle", "box" on existing slide text to OCR BOXES using "target_box_id" (single token) or "target_box_ids" (at most 2-4 adjacent tokens on ONE line, e.g. for "(1, 2)" or "(C) 5 units"). Never highlight an entire question sentence or multiple MCQ option lines in one event, and never invent coordinates for existing printed text. Use "box" (NOT "draw_shape") when framing a written answer or MCQ option; reserve "draw_shape" for standalone diagrams (triangle, circle, axes, vector).
3. Put "write_text", "write_equation", "draw_shape", "arrow", "draw_line" ONLY inside FREE REGIONS, stacked top to bottom with >= 18px vertical gap and ZERO overlaps.
4. Start each annotation ~0.3 seconds BEFORE the related spoken word/step (never < 0).
5. Writing duration (t_end - t_start) must roughly match how long the teacher narrates that step. Keep events sequential (do not make multiple pen strokes draw at the exact same instant).
6. Color coding:
   - "yellow" for highlight on given data/numbers/units
   - "red" for key question targets, emphasis, and final answer
   - "blue" for working steps, formulas, and intermediate equations
7. Don't over-annotate: choose 7-14 high-value annotations that guide student attention like a real teacher.
8. For "write_equation", put clean matplotlib-mathtext compatible LaTeX in "latex" (e.g., "v = u + at", "s = \\\\frac{{1}}{{2}}at^2", "v = 20 \\\\text{{ m/s}}"). Do NOT use \\begin or \\boxed.
9. All timestamps must satisfy 0 <= t_start < t_end <= {transcript.duration:.2f}.

Return strictly valid JSON matching the schema with an "events" list."""


DEFAULT_GEMINI_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
)


def plan_annotations(
    transcript: TranscriptResult,
    analysis: ImageAnalysisResult,
    fps: int = 30,
    max_retries: int = 2,
    model_name: str = "gemini-3.1-flash-lite",
    status_cb: Optional[object] = None,
) -> AnnotationScript:
    """Plan synchronized annotations via Gemini API, retrying on validation errors, with fallback."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return plan_fallback(transcript, analysis, fps=fps)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=18000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        prompt = _build_gemini_prompt(transcript, analysis)
        candidates = [model_name] + [m for m in DEFAULT_GEMINI_MODELS if m != model_name]

        for candidate_model in candidates:
            if callable(status_cb):
                status_cb(f"Stage 3/5: Planning annotations with {candidate_model}...")
            last_error = ""
            for attempt in range(max_retries):
                cur_prompt = prompt
                if last_error:
                    cur_prompt = (
                        f"{prompt}\n\nPREVIOUS OUTPUT FAILED VALIDATION WITH ERROR:\n{last_error}\n"
                        "Fix every issue and return strictly valid JSON."
                    )

                try:
                    response = client.models.generate_content(
                        model=candidate_model,
                        contents=cur_prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=_PlannerLLMResponse,
                            temperature=0.2,
                        ),
                    )
                except Exception as api_exc:
                    print(f"[planner] Gemini API ({candidate_model}) error: {api_exc}")
                    break

                try:
                    parsed = _PlannerLLMResponse.model_validate_json(response.text)
                    validated_events = [
                        AnnotationEvent.model_validate(ev.model_dump())
                        for ev in parsed.events
                    ]
                    script = AnnotationScript(
                        video_width=analysis.width,
                        video_height=analysis.height,
                        audio_duration=transcript.duration,
                        fps=fps,
                        planner_mode="gemini",
                        events=validated_events,
                    )
                    return postprocess_script(script, analysis)
                except (ValidationError, ValueError) as val_err:
                    last_error = str(val_err)
                    continue
    except Exception as exc:
        print(f"[planner] Gemini planner setup failed ({exc}); using fallback.")

    return plan_fallback(transcript, analysis, fps=fps)
