"""Pydantic schemas shared across all stages of the Automated Annotation System."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class WordTimestamp(BaseModel):
    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    probability: Optional[float] = None


class SentenceSegment(BaseModel):
    text: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)
    words: list[WordTimestamp] = Field(default_factory=list)


class TranscriptResult(BaseModel):
    language: str = "en"
    language_probability: float = 1.0
    duration: float = Field(gt=0.0)
    words: list[WordTimestamp] = Field(default_factory=list)
    sentences: list[SentenceSegment] = Field(default_factory=list)


class BBox(BaseModel):
    x1: int = Field(ge=0)
    y1: int = Field(ge=0)
    x2: int = Field(gt=0)
    y2: int = Field(gt=0)

    @model_validator(mode="after")
    def _check_order(self) -> "BBox":
        if self.x2 <= self.x1:
            raise ValueError(f"bbox x2 ({self.x2}) must be > x1 ({self.x1})")
        if self.y2 <= self.y1:
            raise ValueError(f"bbox y2 ({self.y2}) must be > y1 ({self.y1})")
        return self

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)

    def overlaps(self, other: "BBox", padding: int = 0) -> bool:
        return not (
            self.x2 + padding <= other.x1
            or other.x2 + padding <= self.x1
            or self.y2 + padding <= other.y1
            or other.y2 + padding <= self.y1
        )


class OCRBox(BaseModel):
    id: int = Field(ge=0)
    text: str
    bbox: BBox
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: Literal["easyocr", "tesseract", "gemini_vision"] = "easyocr"


class FreeRegion(BaseModel):
    id: str
    bbox: BBox
    area: int = Field(gt=0)
    rank: int = Field(ge=1)


class ImageAnalysisResult(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    ocr_boxes: list[OCRBox] = Field(default_factory=list)
    free_regions: list[FreeRegion] = Field(default_factory=list)


AnnotationType = Literal[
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

ShapeKind = Literal[
    "rectangle",
    "circle",
    "ellipse",
    "triangle",
    "axes",
    "vector",
]


class AnnotationEvent(BaseModel):
    id: str = Field(min_length=1)
    t_start: float = Field(ge=0.0)
    t_end: float = Field(gt=0.0)
    type: AnnotationType
    color: str = Field(default="blue")
    target_box_id: Optional[int] = Field(default=None, ge=0)
    target_box_ids: Optional[list[int]] = None
    bbox: Optional[BBox] = None
    points: Optional[list[list[int]]] = None
    shape: Optional[ShapeKind] = None
    text: Optional[str] = None
    latex: Optional[str] = None
    region_id: Optional[str] = None
    reason: Optional[str] = None

    @model_validator(mode="after")
    def _validate_event(self) -> "AnnotationEvent":
        if self.t_end <= self.t_start:
            raise ValueError(
                f"Event {self.id}: t_end ({self.t_end}) must be > t_start ({self.t_start})"
            )

        if self.type in ("highlight", "underline", "circle", "box"):
            if self.target_box_id is None and not self.target_box_ids and self.bbox is None:
                raise ValueError(
                    f"Event {self.id} ({self.type}) requires target_box_id, target_box_ids, or bbox"
                )
        elif self.type == "write_text":
            if not (self.text and self.text.strip()):
                raise ValueError(f"Event {self.id} (write_text) requires non-empty text")
            if self.bbox is None:
                raise ValueError(f"Event {self.id} (write_text) requires bbox")
        elif self.type == "write_equation":
            if not ((self.latex and self.latex.strip()) or (self.text and self.text.strip())):
                raise ValueError(
                    f"Event {self.id} (write_equation) requires non-empty latex or text"
                )
            if self.bbox is None:
                raise ValueError(f"Event {self.id} (write_equation) requires bbox")
        elif self.type in ("arrow", "draw_line"):
            if self.points is not None:
                if len(self.points) < 2:
                    raise ValueError(
                        f"Event {self.id} ({self.type}) points must have at least 2 [x, y] points"
                    )
                for pt in self.points:
                    if len(pt) != 2:
                        raise ValueError(
                            f"Event {self.id} ({self.type}) each point must be [x, y], got {pt}"
                        )
            elif self.bbox is None:
                raise ValueError(
                    f"Event {self.id} ({self.type}) requires points or bbox"
                )
        elif self.type == "draw_shape":
            if self.bbox is None:
                raise ValueError(f"Event {self.id} (draw_shape) requires bbox")
            if self.shape is None:
                self.shape = "rectangle"

        return self


class AnnotationScript(BaseModel):
    video_width: int = Field(gt=0)
    video_height: int = Field(gt=0)
    audio_duration: float = Field(gt=0.0)
    fps: int = Field(default=30, ge=1, le=120)
    planner_mode: Literal["gemini", "fallback", "manual"] = "gemini"
    events: list[AnnotationEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_timeline(self) -> "AnnotationScript":
        for ev in self.events:
            if ev.t_end > self.audio_duration + 0.05:
                raise ValueError(
                    f"Event {ev.id} t_end ({ev.t_end}) exceeds audio_duration ({self.audio_duration})"
                )
        return self
