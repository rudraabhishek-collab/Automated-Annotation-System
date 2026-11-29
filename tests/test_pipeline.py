"""Tests for schema validation, timing sync, no-overlap layout, image analysis, and rendering."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from stages.analyze_image import find_free_regions
from stages.planner import plan_fallback, postprocess_script
from stages.renderer import render_single_frame_at
from stages.schemas import (
    AnnotationEvent,
    AnnotationScript,
    BBox,
    FreeRegion,
    ImageAnalysisResult,
    OCRBox,
    SentenceSegment,
    TranscriptResult,
    WordTimestamp,
)


def _sample_analysis() -> ImageAnalysisResult:
    return ImageAnalysisResult(
        width=1920,
        height=1080,
        ocr_boxes=[
            OCRBox(id=0, text="4", bbox=BBox(x1=620, y1=130, x2=655, y2=175)),
            OCRBox(id=1, text="m/s^2", bbox=BBox(x1=665, y1=130, x2=765, y2=175)),
            OCRBox(id=2, text="5", bbox=BBox(x1=820, y1=130, x2=850, y2=175)),
            OCRBox(id=3, text="velocity", bbox=BBox(x1=350, y1=195, x2=490, y2=240)),
        ],
        free_regions=[
            FreeRegion(id="R0", bbox=BBox(x1=60, y1=380, x2=1860, y2=1020), area=1800 * 640, rank=1),
        ],
    )


def _sample_transcript() -> TranscriptResult:
    words = [
        WordTimestamp(word="accelerates", start=4.2, end=4.8),
        WordTimestamp(word="at", start=4.8, end=5.0),
        WordTimestamp(word="4", start=5.1, end=5.4),
        WordTimestamp(word="meters", start=5.4, end=5.8),
        WordTimestamp(word="for", start=6.2, end=6.4),
        WordTimestamp(word="5", start=6.5, end=6.8),
        WordTimestamp(word="seconds.", start=6.8, end=7.3),
        WordTimestamp(word="Find", start=8.0, end=8.3),
        WordTimestamp(word="velocity.", start=8.4, end=9.1),
        WordTimestamp(word="v", start=10.0, end=10.2),
        WordTimestamp(word="equals", start=10.2, end=10.6),
        WordTimestamp(word="u", start=10.6, end=10.8),
        WordTimestamp(word="plus", start=10.8, end=11.1),
        WordTimestamp(word="a", start=11.1, end=11.3),
        WordTimestamp(word="t.", start=11.3, end=11.7),
        WordTimestamp(word="v", start=13.0, end=13.2),
        WordTimestamp(word="equals", start=13.2, end=13.6),
        WordTimestamp(word="20", start=13.6, end=14.1),
        WordTimestamp(word="meters", start=14.1, end=14.5),
        WordTimestamp(word="per", start=14.5, end=14.7),
        WordTimestamp(word="second.", start=14.7, end=15.3),
    ]
    sentences = [
        SentenceSegment(
            text="accelerates at 4 meters for 5 seconds.",
            start=4.2,
            end=7.3,
            words=words[:7],
        ),
        SentenceSegment(
            text="Find velocity.",
            start=8.0,
            end=9.1,
            words=words[7:9],
        ),
        SentenceSegment(
            text="v equals u plus a t.",
            start=10.0,
            end=11.7,
            words=words[9:15],
        ),
        SentenceSegment(
            text="v equals 20 meters per second.",
            start=13.0,
            end=15.3,
            words=words[15:],
        ),
    ]
    return TranscriptResult(language="en", language_probability=0.99, duration=16.5, words=words, sentences=sentences)


def test_schema_validation_rejects_bad_events() -> None:
    # t_end <= t_start should fail
    with pytest.raises(ValidationError):
        AnnotationEvent(
            id="E01",
            t_start=5.0,
            t_end=4.0,
            type="highlight",
            target_box_id=0,
        )

    # highlight without target_box_id or bbox should fail
    with pytest.raises(ValidationError):
        AnnotationEvent(
            id="E02",
            t_start=1.0,
            t_end=2.0,
            type="highlight",
        )

    # write_text without text should fail
    with pytest.raises(ValidationError):
        AnnotationEvent(
            id="E03",
            t_start=1.0,
            t_end=2.0,
            type="write_text",
            bbox=BBox(x1=100, y1=400, x2=400, y2=470),
            text="   ",
        )

    # event exceeding audio_duration should fail script validation
    with pytest.raises(ValidationError):
        AnnotationScript(
            video_width=1920,
            video_height=1080,
            audio_duration=10.0,
            events=[
                AnnotationEvent(
                    id="E01",
                    t_start=8.0,
                    t_end=12.5,
                    type="highlight",
                    target_box_id=0,
                )
            ],
        )


def test_timing_sync_and_grounding_postprocessor() -> None:
    analysis = _sample_analysis()
    # Deliberately pass ungrounded highlight bbox, out-of-bounds write box, and out-of-range times
    raw_script = AnnotationScript(
        video_width=1920,
        video_height=1080,
        audio_duration=15.0,
        events=[
            AnnotationEvent(
                id="E1",
                t_start=0.5,
                t_end=1.4,
                type="highlight",
                color="yellow",
                target_box_id=0,
                bbox=BBox(x1=1, y1=1, x2=10, y2=10),  # should be overwritten by OCR box 0!
            ),
            AnnotationEvent(
                id="E2",
                t_start=14.2,
                t_end=14.9,
                type="write_text",
                color="blue",
                text="Step 1: v = u + at",
                bbox=BBox(x1=100, y1=420, x2=700, y2=490),
            ),
            AnnotationEvent(
                id="E3",
                t_start=14.5,
                t_end=15.0,
                type="write_equation",
                color="red",
                latex="v = 20 \\text{ m/s}",
                bbox=BBox(x1=100, y1=430, x2=700, y2=500),  # overlaps E2!
            ),
        ],
    )

    fixed = postprocess_script(raw_script, analysis)
    assert len(fixed.events) == 3

    # Grounding restored exact OCR bbox for E1
    assert fixed.events[0].bbox == analysis.ocr_boxes[0].bbox

    # All timings strictly inside [0, audio_duration]
    for ev in fixed.events:
        assert 0.0 <= ev.t_start < ev.t_end <= fixed.audio_duration

    # No overlap between written elements E2 and E3
    b2 = fixed.events[1].bbox
    b3 = fixed.events[2].bbox
    assert b2 is not None and b3 is not None
    assert not b2.overlaps(b3, padding=4)


def test_fallback_planner_sync_and_no_overlap() -> None:
    analysis = _sample_analysis()
    transcript = _sample_transcript()
    script = plan_fallback(transcript, analysis)

    assert script.planner_mode == "fallback"
    assert len(script.events) >= 4

    # Check timing sync & lead-in on grounded highlights
    hl_events = [e for e in script.events if e.type == "highlight"]
    assert len(hl_events) >= 1
    assert hl_events[0].target_box_id == 0
    # Word "4" starts at 5.1s -> highlight starts ~0.3s before = 4.8s
    assert 4.6 <= hl_events[0].t_start <= 5.0

    # Check zero overlaps among written text/equations
    write_boxes = [e.bbox for e in script.events if e.type in ("write_text", "write_equation") and e.bbox is not None]
    for i in range(len(write_boxes)):
        for j in range(i + 1, len(write_boxes)):
            assert not write_boxes[i].overlaps(write_boxes[j], padding=4), (
                f"Written boxes {i} and {j} overlap: {write_boxes[i]} vs {write_boxes[j]}"
            )

    # Check no duplicate consecutive equations/steps
    seen_texts = [
        (e.latex or e.text or "").replace(" ", "").lower()
        for e in script.events
        if e.type in ("write_text", "write_equation")
    ]
    assert len(seen_texts) == len(set(seen_texts))


def test_free_space_detection_avoids_text() -> None:
    img = Image.new("RGB", (1280, 720), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 1240, 220], fill=(30, 40, 60))
    arr = np.array(img, dtype=np.uint8)
    ocr = [OCRBox(id=0, text="Question", bbox=BBox(x1=60, y1=60, x2=400, y2=120))]

    regions = find_free_regions(arr, ocr)
    assert len(regions) >= 1
    r0 = regions[0]
    assert r0.bbox.y1 >= 220
    assert r0.bbox.width >= 800
    assert r0.bbox.height >= 350


def test_renderer_frame_output(tmp_path) -> None:
    img_path = tmp_path / "bg.png"
    img = Image.new("RGB", (1280, 720), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([100, 80, 260, 120], fill=(20, 20, 20))
    img.save(img_path)

    analysis = _sample_analysis()
    script = AnnotationScript(
        video_width=1280,
        video_height=720,
        audio_duration=5.0,
        fps=30,
        events=[
            AnnotationEvent(
                id="E01",
                t_start=0.2,
                t_end=1.2,
                type="highlight",
                color="yellow",
                bbox=BBox(x1=100, y1=80, x2=260, y2=120),
            ),
            AnnotationEvent(
                id="E02",
                t_start=1.3,
                t_end=2.8,
                type="write_equation",
                color="blue",
                latex=r"s = ut + \frac{1}{2}at^2",
                bbox=BBox(x1=120, y1=320, x2=680, y2=400),
            ),
            AnnotationEvent(
                id="E03",
                t_start=2.9,
                t_end=4.2,
                type="circle",
                color="red",
                bbox=BBox(x1=120, y1=320, x2=480, y2=400),
            ),
        ],
    )

    frame = render_single_frame_at(img_path, script, t=2.0, analysis=analysis, debug=True)
    assert frame.shape == (720, 1280, 3)
    assert frame.dtype == np.uint8
    # Printed dark box inside highlight must remain dark (multiply blend!)
    assert frame[100, 180].mean() < 60
