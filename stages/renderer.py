"""Stage 4: Naturalistic annotation renderer (30 fps, organic strokes, handwriting, LaTeX)."""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/mpl").resolve()))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from stages.schemas import AnnotationEvent, AnnotationScript, BBox, ImageAnalysisResult

# Consistent PW-style color palette (RGB)
COLOR_PALETTE: dict[str, tuple[int, int, int]] = {
    "yellow": (253, 224, 71),
    "red": (220, 38, 38),
    "blue": (29, 78, 216),
    "green": (21, 128, 61),
    "black": (24, 24, 27),
    "orange": (234, 88, 12),
    "purple": (126, 34, 206),
}


def resolve_color(color_str: str) -> tuple[int, int, int]:
    c = (color_str or "blue").strip().lower()
    if c in COLOR_PALETTE:
        return COLOR_PALETTE[c]
    if c.startswith("#") and len(c) == 7:
        try:
            return (int(c[1:3], 16), int(c[3:5], 16), int(c[5:7], 16))
        except ValueError:
            pass
    return COLOR_PALETTE["blue"]


def _seed_from_id(event_id: str) -> int:
    return int(hashlib.md5(event_id.encode("utf-8")).hexdigest()[:8], 16)


def _ease_in_out(u: float, seed: int = 0) -> float:
    """Smooth ease-in-out with subtle micro-hesitation modulation (never linear)."""
    u = max(0.0, min(1.0, u))
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    # Quintic smootherstep for gentle pen acceleration & deceleration
    smooth = u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
    # Tiny hand cadence ripple zeroed at endpoints
    ripple = 0.015 * math.sin(2.0 * math.pi * 2.5 * u + (seed % 17)) * math.sin(math.pi * u)
    return max(0.0, min(1.0, smooth + ripple))


def _find_handwriting_font_path(assets_dir: str | Path = "assets") -> Optional[Path]:
    root = Path(assets_dir)
    for name in ("Bradley Hand Bold.ttf", "Chalkboard.ttc"):
        p = root / name
        if p.exists():
            return p
    for fallback in (
        Path("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf"),
        Path("/System/Library/Fonts/Supplemental/Chalkboard.ttc"),
        Path("/System/Library/Fonts/Noteworthy.ttc"),
    ):
        if fallback.exists():
            return fallback
    return None


def _load_handwriting_font(size: int, assets_dir: str | Path = "assets") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fp = _find_handwriting_font_path(assets_dir)
    if fp is not None:
        try:
            return ImageFont.truetype(str(fp), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _sample_polyline(pts: list[tuple[float, float]], step: float = 3.0) -> list[tuple[float, float]]:
    """Resample a polyline into roughly equidistant points for smooth pressure & animation."""
    if len(pts) < 2:
        return pts
    dense: list[tuple[float, float]] = [pts[0]]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(1, n + 1):
            t = k / n
            dense.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return dense


def _add_hand_jitter(
    pts: list[tuple[float, float]],
    seed: int,
    amp: float = 1.6,
) -> list[tuple[float, float]]:
    """Add organic low- and mid-frequency perpendicular hand wobble along a path."""
    n = len(pts)
    if n < 3:
        return pts
    p1 = (seed % 100) * 0.13
    p2 = ((seed >> 4) % 100) * 0.21
    out: list[tuple[float, float]] = []
    for i, (x, y) in enumerate(pts):
        u = i / max(1, n - 1)
        # Tangent vector
        i0 = max(0, i - 1)
        i1 = min(n - 1, i + 1)
        dx = pts[i1][0] - pts[i0][0]
        dy = pts[i1][1] - pts[i0][1]
        norm = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / norm, dx / norm
        # Taper jitter slightly at very start/end
        env = 0.35 + 0.65 * math.sin(math.pi * u)
        wobble = amp * env * (
            0.65 * math.sin(u * 14.0 + p1) + 0.35 * math.sin(u * 37.0 + p2)
        )
        out.append((x + nx * wobble, y + ny * wobble))
    return out


def _draw_variable_stroke(
    canvas_rgba: np.ndarray,
    pts: list[tuple[float, float]],
    color: tuple[int, int, int],
    base_width: float,
    progress: float,
    seed: int,
    alpha: int = 238,
) -> Optional[tuple[float, float]]:
    """Draw a pressure-varied anti-aliased ink stroke up to `progress` in [0, 1].

    Returns the active tip (x, y) if drawing is in progress, else None.
    """
    if progress <= 0.0 or len(pts) < 2:
        return None

    total = len(pts)
    eased = _ease_in_out(progress, seed)
    end_idx = max(2, int(round(eased * total)))
    active_pts = pts[:end_idx]

    h, w = canvas_rgba.shape[:2]
    # Compute tight ROI to keep per-frame rendering blazing fast
    xs = [p[0] for p in active_pts]
    ys = [p[1] for p in active_pts]
    pad = int(math.ceil(base_width * 2.5)) + 6
    rx1 = max(0, int(math.floor(min(xs))) - pad)
    ry1 = max(0, int(math.floor(min(ys))) - pad)
    rx2 = min(w, int(math.ceil(max(xs))) + pad)
    ry2 = min(h, int(math.ceil(max(ys))) + pad)
    if rx2 <= rx1 or ry2 <= ry1:
        return active_pts[-1]

    # Draw grayscale stroke mask in ROI using 2x supersampling for crisp anti-aliasing
    rw, rh = rx2 - rx1, ry2 - ry1
    mask = np.zeros((rh, rw), dtype=np.uint8)
    phase = (seed % 73) * 0.17

    n_act = len(active_pts)
    for i in range(n_act - 1):
        u = i / max(1, total - 1)
        # Natural pen pressure: gentle start/end taper + rhythmic pressure variation
        taper = min(1.0, (i + 1) / 5.0) * min(1.0, (total - i) / 5.0)
        pressure = 0.78 + 0.28 * taper + 0.14 * math.sin(u * 19.0 + phase)
        rad = max(1, int(round(0.5 * base_width * pressure)))

        x0 = int(round(active_pts[i][0] - rx1))
        y0 = int(round(active_pts[i][1] - ry1))
        x1 = int(round(active_pts[i + 1][0] - rx1))
        y1 = int(round(active_pts[i + 1][1] - ry1))
        cv2.line(mask, (x0, y0), (x1, y1), 255, thickness=max(1, rad * 2), lineType=cv2.LINE_AA)

    # Composite into canvas_rgba using max-alpha blending so overlapping joints don't darken weirdly
    roi = canvas_rgba[ry1:ry2, rx1:rx2]
    ink_alpha = (mask.astype(np.float32) / 255.0) * (alpha / 255.0)
    cur_a = roi[:, :, 3].astype(np.float32) / 255.0
    out_a = ink_alpha + cur_a * (1.0 - ink_alpha)
    safe_a = np.maximum(out_a, 1e-5)

    for c_idx in range(3):
        fg = float(color[c_idx])
        bg = roi[:, :, c_idx].astype(np.float32)
        blended = (fg * ink_alpha + bg * cur_a * (1.0 - ink_alpha)) / safe_a
        roi[:, :, c_idx] = np.clip(blended, 0, 255).astype(np.uint8)
    roi[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    return active_pts[-1]


def _draw_multistroke(
    canvas_rgba: np.ndarray,
    strokes: list[list[tuple[float, float]]],
    color: tuple[int, int, int],
    base_width: float,
    progress: float,
    seed: int,
    pause_fraction: float = 0.08,
) -> Optional[tuple[float, float]]:
    """Animate multiple strokes sequentially with small natural pen-lift pauses between them."""
    if not strokes or progress <= 0.0:
        return None
    k = len(strokes)
    if k == 1:
        return _draw_variable_stroke(canvas_rgba, strokes[0], color, base_width, progress, seed)

    lengths = [max(1.0, sum(math.hypot(s[i + 1][0] - s[i][0], s[i + 1][1] - s[i][1]) for i in range(len(s) - 1))) for s in strokes]
    total_len = sum(lengths)
    total_pause = min(0.28, pause_fraction * (k - 1))
    draw_budget = 1.0 - total_pause
    pause_each = total_pause / (k - 1)

    cursor = 0.0
    tip: Optional[tuple[float, float]] = None
    for idx, stroke in enumerate(strokes):
        span = draw_budget * (lengths[idx] / total_len)
        s_start = cursor
        s_end = cursor + span
        if progress >= s_end:
            _draw_variable_stroke(canvas_rgba, stroke, color, base_width, 1.0, seed + idx * 31)
            tip = stroke[-1]
        elif progress > s_start:
            local_u = (progress - s_start) / max(1e-5, span)
            tip = _draw_variable_stroke(canvas_rgba, stroke, color, base_width, local_u, seed + idx * 31)
            return tip
        cursor = s_end + pause_each
    return tip


def _build_underline_path(bbox: BBox, seed: int) -> list[tuple[float, float]]:
    y_base = float(bbox.y2) + 4.0
    x1 = float(bbox.x1) - 4.0
    x2 = float(bbox.x2) + 6.0
    # Gentle natural upward/downward arch
    arch = -3.0 + (seed % 5) * 1.2
    ctrl_pts: list[tuple[float, float]] = []
    steps = 28
    for i in range(steps + 1):
        u = i / steps
        x = x1 + u * (x2 - x1)
        y = y_base + arch * math.sin(math.pi * u) + 1.2 * (u - 0.5)
        ctrl_pts.append((x, y))
    return _add_hand_jitter(_sample_polyline(ctrl_pts, step=3.0), seed, amp=1.8)


def _build_circle_path(bbox: BBox, seed: int) -> list[tuple[float, float]]:
    cx, cy = bbox.center
    rx = max(20.0, bbox.width * 0.5 + 16.0)
    ry = max(14.0, bbox.height * 0.5 + 11.0)
    # Start near top-left (-125 deg) and sweep ~382 deg for realistic closing overshoot!
    start_ang = -math.radians(125 + (seed % 18))
    sweep = math.radians(380 + (seed % 14))
    pts: list[tuple[float, float]] = []
    steps = 90
    tilt = math.radians(-4 + (seed % 9))
    ct, st = math.cos(tilt), math.sin(tilt)
    for i in range(steps + 1):
        u = i / steps
        ang = start_ang + u * sweep
        # Slight spiral inward on overshoot so closing tail tucks nicely
        rad_scale = 1.0 - 0.06 * max(0.0, (u - 0.90) / 0.10)
        ex = rx * rad_scale * math.cos(ang)
        ey = ry * rad_scale * math.sin(ang)
        px = cx + ex * ct - ey * st
        py = cy + ex * st + ey * ct
        pts.append((px, py))
    return _add_hand_jitter(_sample_polyline(pts, step=3.0), seed, amp=2.0)


def _build_box_strokes(bbox: BBox, seed: int) -> list[list[tuple[float, float]]]:
    pad_x, pad_y = 10.0, 7.0
    x1, y1 = float(bbox.x1) - pad_x, float(bbox.y1) - pad_y
    x2, y2 = float(bbox.x2) + pad_x, float(bbox.y2) + pad_y
    ov = 4.0  # slight corner overshoot like a real hand box
    # 4 natural strokes: top, right, bottom, left (or top+right, bottom+left)
    top = _add_hand_jitter(_sample_polyline([(x1 - ov, y1), (x2 + ov, y1 + 1.5)], 3.0), seed + 1, 1.5)
    right = _add_hand_jitter(_sample_polyline([(x2, y1 - ov), (x2 - 1.0, y2 + ov)], 3.0), seed + 2, 1.5)
    bottom = _add_hand_jitter(_sample_polyline([(x2 + ov, y2), (x1 - ov, y2 - 1.5)], 3.0), seed + 3, 1.5)
    left = _add_hand_jitter(_sample_polyline([(x1, y2 + ov), (x1 + 1.0, y1 - ov)], 3.0), seed + 4, 1.5)
    return [top, right, bottom, left]


def _build_arrow_strokes(
    points: Optional[list[list[int]]],
    bbox: Optional[BBox],
    seed: int,
) -> list[list[tuple[float, float]]]:
    if points and len(points) >= 2:
        pts = [(float(p[0]), float(p[1])) for p in points]
    elif bbox is not None:
        pts = [(float(bbox.x1), float(bbox.center[1])), (float(bbox.x2), float(bbox.center[1]))]
    else:
        pts = [(100.0, 100.0), (260.0, 100.0)]

    # If 2 points, add gentle quadratic Bezier arc so arrow looks hand-drawn
    if len(pts) == 2:
        p0, p2 = pts[0], pts[1]
        dx, dy = p2[0] - p0[0], p2[1] - p0[1]
        dist = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / dist, dx / dist
        bend = min(28.0, dist * 0.12) * (1.0 if seed % 2 == 0 else -1.0)
        p1 = ((p0[0] + p2[0]) / 2.0 + nx * bend, (p0[1] + p2[1]) / 2.0 + ny * bend)
        shaft_raw = [
            (
                (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t**2 * p2[0],
                (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t**2 * p2[1],
            )
            for t in np.linspace(0.0, 1.0, 32)
        ]
    else:
        shaft_raw = pts

    shaft = _add_hand_jitter(_sample_polyline(shaft_raw, 3.0), seed, amp=1.4)
    tip = shaft[-1]
    prev = shaft[max(0, len(shaft) - 6)]
    ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
    head_len = 18.0
    spread = math.radians(28)
    b1 = _add_hand_jitter(
        _sample_polyline(
            [
                (tip[0] - head_len * math.cos(ang - spread), tip[1] - head_len * math.sin(ang - spread)),
                tip,
            ],
            2.5,
        ),
        seed + 11,
        0.9,
    )
    b2 = _add_hand_jitter(
        _sample_polyline(
            [
                tip,
                (tip[0] - head_len * math.cos(ang + spread), tip[1] - head_len * math.sin(ang + spread)),
            ],
            2.5,
        ),
        seed + 23,
        0.9,
    )
    return [shaft, b1, b2]


def _build_shape_strokes(ev: AnnotationEvent, seed: int) -> list[list[tuple[float, float]]]:
    bbox = ev.bbox or BBox(x1=100, y1=100, x2=300, y2=240)
    kind = ev.shape or "rectangle"
    if kind == "rectangle":
        return _build_box_strokes(bbox, seed)
    if kind in ("circle", "ellipse"):
        return [_build_circle_path(bbox, seed)]
    if kind == "triangle":
        x1, y1, x2, y2 = float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2)
        top = ((x1 + x2) / 2.0, y1)
        br = (x2, y2)
        bl = (x1, y2)
        return [
            _add_hand_jitter(_sample_polyline([top, br], 3.0), seed + 1, 1.6),
            _add_hand_jitter(_sample_polyline([br, bl], 3.0), seed + 2, 1.6),
            _add_hand_jitter(_sample_polyline([bl, top], 3.0), seed + 3, 1.6),
        ]
    if kind == "axes":
        x1, y1, x2, y2 = float(bbox.x1), float(bbox.y1), float(bbox.x2), float(bbox.y2)
        origin = (x1 + 24.0, y2 - 24.0)
        y_axis = _build_arrow_strokes([[int(origin[0]), int(origin[1])], [int(origin[0]), int(y1)]], None, seed + 1)
        x_axis = _build_arrow_strokes([[int(origin[0]), int(origin[1])], [int(x2), int(origin[1])]], None, seed + 2)
        return y_axis + x_axis
    if kind == "vector":
        return _build_arrow_strokes(
            [[bbox.x1, bbox.y2], [bbox.x2, bbox.y1]],
            bbox,
            seed,
        )
    return _build_box_strokes(bbox, seed)


def _render_highlight_band(
    highlight_tint_layer: np.ndarray,
    bbox: BBox,
    color: tuple[int, int, int],
    progress: float,
    seed: int,
    opacity: float = 0.52,
) -> Optional[tuple[float, float]]:
    """Paint a semi-transparent organic highlighter sweep into the multiply tint layer.

    `highlight_tint_layer` is uint8 RGB initialized to 255 (neutral for multiply blend).
    """
    if progress <= 0.0:
        return None
    h, w = highlight_tint_layer.shape[:2]
    eased = _ease_in_out(progress, seed)

    pad_x = 8
    pad_y = max(3, int(bbox.height * 0.12))
    x1 = max(0, bbox.x1 - pad_x)
    y1 = max(0, bbox.y1 - pad_y)
    x2 = min(w, bbox.x2 + pad_x)
    y2 = min(h, bbox.y2 + pad_y)
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return None

    cur_x2 = x1 + int(round(eased * (x2 - x1)))
    if cur_x2 <= x1 + 1:
        return (float(x1), float((y1 + y2) / 2.0))

    # Build organic polygon with uneven top/bottom edges & slanted marker chisel tip
    band_w = cur_x2 - x1
    n_seg = max(6, band_w // 8)
    xs = np.linspace(x1, cur_x2, n_seg)
    p1 = (seed % 50) * 0.23
    p2 = ((seed >> 3) % 50) * 0.31
    slant = max(3.0, (y2 - y1) * 0.18)

    top_pts = []
    bot_pts = []
    for x in xs:
        u = (x - x1) / max(1.0, float(x2 - x1))
        jit_t = 2.0 * math.sin(u * 18.0 + p1) + 1.1 * math.cos(u * 41.0 + p2)
        jit_b = 2.0 * math.cos(u * 16.0 + p2) + 1.1 * math.sin(u * 35.0 + p1)
        top_pts.append([int(round(x + slant * 0.4)), int(round(y1 + jit_t))])
        bot_pts.append([int(round(x - slant * 0.4)), int(round(y2 + jit_b))])

    poly = np.array(top_pts + bot_pts[::-1], dtype=np.int32)
    roi_y1 = max(0, y1 - 8)
    roi_y2 = min(h, y2 + 8)
    roi_x1 = max(0, x1 - 8)
    roi_x2 = min(w, cur_x2 + 10)
    poly_local = poly - np.array([[roi_x1, roi_y1]], dtype=np.int32)

    mask = np.zeros((roi_y2 - roi_y1, roi_x2 - roi_x1), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_local], 255, lineType=cv2.LINE_AA)
    # Soft feather on marker edge
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Target multiply tint value when fully painted: (1 - opacity)*255 + opacity*color
    target_rgb = np.array(
        [255.0 * (1.0 - opacity) + c * opacity for c in color],
        dtype=np.float32,
    )
    m_f = (mask.astype(np.float32) / 255.0)[:, :, None]
    roi = highlight_tint_layer[roi_y1:roi_y2, roi_x1:roi_x2].astype(np.float32)
    # Minimum blend in tint space prevents double-darkening if highlights overlap
    tinted = 255.0 * (1.0 - m_f) + target_rgb[None, None, :] * m_f
    out = np.minimum(roi, tinted)
    highlight_tint_layer[roi_y1:roi_y2, roi_x1:roi_x2] = np.clip(out, 0, 255).astype(np.uint8)

    return (float(cur_x2), float((y1 + y2) / 2.0))


def _fallback_unicode_math(latex: str) -> str:
    s = latex.strip().strip("$")
    s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\vec\{([^}]*)\}", r"\1", s)
    repl = {
        r"\times": "×",
        r"\cdot": "·",
        r"\Delta": "Δ",
        r"\theta": "θ",
        r"\alpha": "α",
        r"\beta": "β",
        r"\pi": "π",
        r"\sqrt": "√",
        r"\approx": "≈",
        r"\leq": "≤",
        r"\geq": "≥",
        r"\rightarrow": "→",
        "^2": "²",
        "^3": "³",
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    return s.replace("\\", "")


@dataclass
class _BitmapRenderCache:
    """Pre-rendered RGBA bitmap and column ink centroids for write_text / write_equation."""

    rgba: np.ndarray  # shape (H, W, 4)
    origin_x: int
    origin_y: int
    col_y_centroids: np.ndarray  # length W, y centroid in global coords (or NaN if empty col)
    active_cols: np.ndarray  # indices of columns that contain ink


def _prepare_text_bitmap(
    text: str,
    bbox: BBox,
    color: tuple[int, int, int],
    assets_dir: str | Path = "assets",
) -> _BitmapRenderCache:
    """Render handwritten text into a tight RGBA bitmap sized cleanly inside bbox."""
    # Auto-fit font size to bbox height & width
    max_h = max(28, bbox.height)
    max_w = max(120, bbox.width)
    font_size = max(26, min(52, int(max_h * 0.72)))

    font = _load_handwriting_font(font_size, assets_dir)
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw = ImageDraw.Draw(dummy)

    # Shrink font until text fits width (or wrap into 2 lines if long)
    lines = [text.strip()]
    while font_size > 24:
        font = _load_handwriting_font(font_size, assets_dir)
        tb = draw.textbbox((0, 0), lines[0], font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        if tw <= max_w - 16 and th <= max_h - 6:
            break
        if font_size <= 30 and " " in text and len(lines) == 1:
            # Wrap into 2 balanced lines
            words = text.split()
            mid = max(1, len(words) // 2)
            lines = [" ".join(words[:mid]), " ".join(words[mid:])]
            tb1 = draw.textbbox((0, 0), lines[0], font=font)
            tb2 = draw.textbbox((0, 0), lines[1], font=font)
            if max(tb1[2] - tb1[0], tb2[2] - tb2[0]) <= max_w - 16:
                break
        font_size -= 2

    line_gap = 6
    boxes = [draw.textbbox((0, 0), ln, font=font) for ln in lines]
    pad = 12
    bmp_w = max(40, max(b[2] - b[0] for b in boxes) + pad * 2)
    bmp_h = max(32, sum(b[3] - b[1] for b in boxes) + line_gap * (len(lines) - 1) + pad * 2)

    img = Image.new("RGBA", (bmp_w, bmp_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y_cur = pad
    for ln, b in zip(lines, boxes):
        d.text((pad - b[0], y_cur - b[1]), ln, font=font, fill=(color[0], color[1], color[2], 242))
        y_cur += (b[3] - b[1]) + line_gap

    arr = np.array(img, dtype=np.uint8)
    return _build_bitmap_cache(arr, bbox.x1, bbox.y1)


def _prepare_equation_bitmap(
    latex: str,
    bbox: BBox,
    color: tuple[int, int, int],
    assets_dir: str | Path = "assets",
) -> _BitmapRenderCache:
    """Render LaTeX via matplotlib.mathtext into a crisp RGBA bitmap sized to bbox."""
    clean_tex = latex.strip().strip("$")
    # matplotlib mathtext uses \mathrm or plain spacing; replace \text{...} -> \mathrm{...}
    clean_tex = re.sub(r"\\text\{([^}]*)\}", lambda m: r"\mathrm{" + m.group(1).replace(" ", r"\ ") + "}", clean_tex)
    expr = f"${clean_tex}$"

    rgb_norm = (color[0] / 255.0, color[1] / 255.0, color[2] / 255.0)
    try:
        fig = Figure(figsize=(8.0, 1.6), dpi=220)
        fig.patch.set_alpha(0.0)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.02,
            0.5,
            expr,
            fontsize=24,
            color=rgb_norm,
            va="center",
            ha="left",
            math_fontfamily="cm",
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="png", transparent=True, bbox_inches="tight", pad_inches=0.08)
        buf.seek(0)
        pil_eq = Image.open(buf).convert("RGBA")

        # Scale cleanly to fit bbox height/width while preserving aspect ratio
        target_h = max(36, min(int(bbox.height * 0.92), 86))
        scale = min(target_h / max(1, pil_eq.height), (bbox.width - 12) / max(1, pil_eq.width))
        scale = max(0.35, min(scale, 1.45))
        new_w = max(20, int(round(pil_eq.width * scale)))
        new_h = max(20, int(round(pil_eq.height * scale)))
        pil_eq = pil_eq.resize((new_w, new_h), Image.Resampling.LANCZOS)
        arr = np.array(pil_eq, dtype=np.uint8)
        y_off = bbox.y1 + max(0, (bbox.height - new_h) // 2)
        return _build_bitmap_cache(arr, bbox.x1, y_off)
    except Exception:
        return _prepare_text_bitmap(_fallback_unicode_math(latex), bbox, color, assets_dir)


def _build_bitmap_cache(arr: np.ndarray, origin_x: int, origin_y: int) -> _BitmapRenderCache:
    alpha = arr[:, :, 3]
    bh, bw = alpha.shape
    ys = np.arange(bh, dtype=np.float32)[:, None]
    col_sums = alpha.sum(axis=0).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        centroids = (alpha.astype(np.float32) * ys).sum(axis=0) / np.where(col_sums > 0, col_sums, 1.0)
    centroids = np.where(col_sums > 0, centroids + origin_y, np.nan)
    active_cols = np.flatnonzero(col_sums > 0)
    return _BitmapRenderCache(
        rgba=arr,
        origin_x=origin_x,
        origin_y=origin_y,
        col_y_centroids=centroids,
        active_cols=active_cols,
    )


def _blit_progressive_bitmap(
    canvas_rgba: np.ndarray,
    cache: _BitmapRenderCache,
    progress: float,
    seed: int,
) -> Optional[tuple[float, float]]:
    """Reveal a pre-rendered text/equation bitmap left-to-right with organic slanted front."""
    if progress <= 0.0:
        return None
    ch, cw = canvas_rgba.shape[:2]
    bh, bw = cache.rgba.shape[:2]
    if bw == 0 or bh == 0:
        return None

    eased = _ease_in_out(progress, seed)
    # Reveal across actual active ink span so leading/trailing blank margin doesn't waste time
    if cache.active_cols.size > 0:
        min_c = int(cache.active_cols[0])
        max_c = int(cache.active_cols[-1]) + 1
    else:
        min_c, max_c = 0, bw

    frontier = min_c + eased * (max_c - min_c)

    # Organic slanted + slightly wavy vertical reveal edge per row
    y_rows = np.arange(bh, dtype=np.float32)
    slant_offset = ((bh * 0.5 - y_rows) / max(1.0, float(bh))) * 14.0
    wave_offset = 3.0 * np.sin(y_rows * 0.25 + (seed % 20))
    row_cut = frontier + slant_offset + wave_offset

    cols = np.arange(bw, dtype=np.float32)[None, :]
    # Soft 6px feather at the active ink frontier for natural wet-ink appearance
    reveal = np.clip((row_cut[:, None] - cols) / 6.0, 0.0, 1.0)

    x1 = max(0, cache.origin_x)
    y1 = max(0, cache.origin_y)
    x2 = min(cw, cache.origin_x + bw)
    y2 = min(ch, cache.origin_y + bh)
    if x2 <= x1 or y2 <= y1:
        return None

    sx1 = x1 - cache.origin_x
    sy1 = y1 - cache.origin_y
    sx2 = sx1 + (x2 - x1)
    sy2 = sy1 + (y2 - y1)

    patch = cache.rgba[sy1:sy2, sx1:sx2]
    rev_slice = reveal[sy1:sy2, sx1:sx2]
    fg_a = (patch[:, :, 3].astype(np.float32) / 255.0) * rev_slice

    roi = canvas_rgba[y1:y2, x1:x2]
    bg_a = roi[:, :, 3].astype(np.float32) / 255.0
    out_a = fg_a + bg_a * (1.0 - fg_a)
    safe_a = np.maximum(out_a, 1e-5)

    for c_idx in range(3):
        fg_c = patch[:, :, c_idx].astype(np.float32)
        bg_c = roi[:, :, c_idx].astype(np.float32)
        roi[:, :, c_idx] = np.clip((fg_c * fg_a + bg_c * bg_a * (1.0 - fg_a)) / safe_a, 0, 255).astype(np.uint8)
    roi[:, :, 3] = np.clip(out_a * 255.0, 0, 255).astype(np.uint8)

    # Track active ink Y centroid at frontier column for realistic pen-tip vertical motion
    col_i = max(0, min(bw - 1, int(round(frontier))))
    # Search small window around col_i for non-NaN centroid
    win = cache.col_y_centroids[max(0, col_i - 6) : min(bw, col_i + 7)]
    valid = win[~np.isnan(win)]
    tip_y = float(np.mean(valid)) if valid.size > 0 else float(cache.origin_y + bh * 0.55)
    tip_x = float(cache.origin_x + col_i)
    return (tip_x, tip_y)


def _draw_pen_cursor(
    frame_rgb: np.ndarray,
    tip_xy: tuple[float, float],
    color: tuple[int, int, int],
    is_highlighter: bool,
    progress: float,
) -> None:
    """Draw a subtle, realistic stylus/marker nib following the active stroke point."""
    # Fade smoothly at start & end of stroke
    fade = min(1.0, progress / 0.08) * min(1.0, (1.0 - progress) / 0.08)
    if fade <= 0.02:
        return

    h, w = frame_rgb.shape[:2]
    tx, ty = int(round(tip_xy[0])), int(round(tip_xy[1]))
    if not (0 <= tx < w and 0 <= ty < h):
        return

    # Work in small local ROI for speed
    rad = 48
    rx1, ry1 = max(0, tx - rad), max(0, ty - rad)
    rx2, ry2 = min(w, tx + rad), min(h, ty + rad)
    lx, ly = tx - rx1, ty - ry1

    overlay = frame_rgb[ry1:ry2, rx1:rx2].copy()
    if is_highlighter:
        # Tilted chisel highlighter tip
        pts = np.array(
            [
                [lx - 2, ly - 8],
                [lx + 8, ly + 4],
                [lx + 34, ly - 24],
                [lx + 24, ly - 36],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [pts], color, lineType=cv2.LINE_AA)
        cv2.polylines(overlay, [pts], True, (60, 60, 70), 2, lineType=cv2.LINE_AA)
    else:
        # Sleek right-handed stylus nib pointing right at (lx, ly)
        # Soft contact glow
        cv2.circle(overlay, (lx, ly), 6, color, -1, lineType=cv2.LINE_AA)
        # Pen cone
        cone = np.array(
            [
                [lx, ly],
                [lx + 14, ly - 7],
                [lx + 8, ly - 15],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [cone], (225, 228, 235), lineType=cv2.LINE_AA)
        cv2.polylines(overlay, [cone], True, (55, 65, 81), 1, lineType=cv2.LINE_AA)
        # Pen barrel
        cv2.line(overlay, (lx + 11, ly - 11), (lx + 38, ly - 38), (38, 44, 58), 9, lineType=cv2.LINE_AA)
        cv2.line(overlay, (lx + 11, ly - 11), (lx + 38, ly - 38), color, 3, lineType=cv2.LINE_AA)

    alpha = 0.72 * fade
    blended = (
        overlay.astype(np.float32) * alpha
        + frame_rgb[ry1:ry2, rx1:rx2].astype(np.float32) * (1.0 - alpha)
    )
    frame_rgb[ry1:ry2, rx1:rx2] = np.clip(blended, 0, 255).astype(np.uint8)


def _draw_debug_overlay(
    frame_rgb: np.ndarray,
    analysis: ImageAnalysisResult,
    script: AnnotationScript,
    t: float,
) -> None:
    """Overlay OCR boxes, free regions, and live event timeline for interview explainability."""
    h, w = frame_rgb.shape[:2]

    # 1. Translucent cyan free-space regions
    overlay = frame_rgb.copy()
    for reg in analysis.free_regions:
        rb = reg.bbox
        cv2.rectangle(overlay, (rb.x1, rb.y1), (rb.x2, rb.y2), (14, 165, 233), -1)
    cv2.addWeighted(overlay, 0.08, frame_rgb, 0.92, 0.0, frame_rgb)

    for reg in analysis.free_regions:
        rb = reg.bbox
        cv2.rectangle(frame_rgb, (rb.x1, rb.y1), (rb.x2, rb.y2), (2, 132, 199), 2, lineType=cv2.LINE_AA)
        cv2.putText(
            frame_rgb,
            f"{reg.id} ({rb.width}x{rb.height})",
            (rb.x1 + 8, rb.y1 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (2, 100, 160),
            2,
            cv2.LINE_AA,
        )

    # 2. OCR boxes with IDs
    for box in analysis.ocr_boxes:
        bb = box.bbox
        cv2.rectangle(frame_rgb, (bb.x1, bb.y1), (bb.x2, bb.y2), (22, 163, 74), 1, lineType=cv2.LINE_AA)
        cv2.putText(
            frame_rgb,
            f"[{box.id}]",
            (bb.x1, max(16, bb.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (21, 128, 61),
            1,
            cv2.LINE_AA,
        )

    # 3. Bottom timeline bar
    bar_h = 44
    cv2.rectangle(frame_rgb, (0, h - bar_h), (w, h), (15, 23, 42), -1)
    dur = max(0.1, script.audio_duration)
    pad_l, pad_r = 240, 24
    track_w = max(100, w - pad_l - pad_r)
    y_mid = h - bar_h // 2

    cv2.line(frame_rgb, (pad_l, y_mid), (pad_l + track_w, y_mid), (71, 85, 105), 4)
    for ev in script.events:
        ex1 = pad_l + int((ev.t_start / dur) * track_w)
        ex2 = pad_l + int((ev.t_end / dur) * track_w)
        c = resolve_color(ev.color)
        active = ev.t_start <= t <= ev.t_end
        cv2.rectangle(
            frame_rgb,
            (ex1, y_mid - (10 if active else 6)),
            (max(ex1 + 4, ex2), y_mid + (10 if active else 6)),
            c,
            -1,
        )

    play_x = pad_l + int(min(1.0, t / dur) * track_w)
    cv2.line(frame_rgb, (play_x, h - bar_h + 4), (play_x, h - 4), (255, 255, 255), 3)
    active_ids = [ev.id for ev in script.events if ev.t_start <= t <= ev.t_end]
    label = f"t={t:5.2f}s/{dur:.1f}s | {script.planner_mode} | {','.join(active_ids) or 'idle'}"
    cv2.putText(
        frame_rgb,
        label,
        (12, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (241, 245, 249),
        1,
        cv2.LINE_AA,
    )


def _render_single_event(
    ev: AnnotationEvent,
    progress: float,
    highlight_tint: np.ndarray,
    ink_rgba: np.ndarray,
    precomputed: dict[str, object],
    assets_dir: str | Path,
) -> Optional[tuple[float, float]]:
    """Render one event at `progress` in [0, 1] onto highlight_tint or ink_rgba."""
    seed = _seed_from_id(ev.id)
    color = resolve_color(ev.color)

    if ev.type == "highlight":
        assert ev.bbox is not None
        return _render_highlight_band(highlight_tint, ev.bbox, color, progress, seed)

    if ev.type == "underline":
        assert ev.bbox is not None
        path = precomputed.get(ev.id)
        if path is None:
            path = _build_underline_path(ev.bbox, seed)
            precomputed[ev.id] = path
        return _draw_variable_stroke(ink_rgba, path, color, 4.2, progress, seed)

    if ev.type == "circle":
        assert ev.bbox is not None
        path = precomputed.get(ev.id)
        if path is None:
            path = _build_circle_path(ev.bbox, seed)
            precomputed[ev.id] = path
        return _draw_variable_stroke(ink_rgba, path, color, 4.0, progress, seed)

    if ev.type == "box":
        assert ev.bbox is not None
        strokes = precomputed.get(ev.id)
        if strokes is None:
            strokes = _build_box_strokes(ev.bbox, seed)
            precomputed[ev.id] = strokes
        return _draw_multistroke(ink_rgba, strokes, color, 3.8, progress, seed)

    if ev.type == "arrow":
        strokes = precomputed.get(ev.id)
        if strokes is None:
            strokes = _build_arrow_strokes(ev.points, ev.bbox, seed)
            precomputed[ev.id] = strokes
        return _draw_multistroke(ink_rgba, strokes, color, 4.0, progress, seed)

    if ev.type == "draw_line":
        pts_list = precomputed.get(ev.id)
        if pts_list is None:
            raw = (
                [(float(p[0]), float(p[1])) for p in ev.points]
                if ev.points
                else [(float(ev.bbox.x1), float(ev.bbox.y1)), (float(ev.bbox.x2), float(ev.bbox.y2))]  # type: ignore[union-attr]
            )
            pts_list = _add_hand_jitter(_sample_polyline(raw, 3.0), seed, 1.5)
            precomputed[ev.id] = pts_list
        return _draw_variable_stroke(ink_rgba, pts_list, color, 3.8, progress, seed)

    if ev.type == "draw_shape":
        strokes = precomputed.get(ev.id)
        if strokes is None:
            strokes = _build_shape_strokes(ev, seed)
            precomputed[ev.id] = strokes
        return _draw_multistroke(ink_rgba, strokes, color, 3.8, progress, seed)

    if ev.type == "write_text":
        assert ev.bbox is not None and ev.text is not None
        cache = precomputed.get(ev.id)
        if cache is None:
            cache = _prepare_text_bitmap(ev.text, ev.bbox, color, assets_dir)
            precomputed[ev.id] = cache
        return _blit_progressive_bitmap(ink_rgba, cache, progress, seed)  # type: ignore[arg-type]

    if ev.type == "write_equation":
        assert ev.bbox is not None
        tex = ev.latex or ev.text or ""
        cache = precomputed.get(ev.id)
        if cache is None:
            cache = _prepare_equation_bitmap(tex, ev.bbox, color, assets_dir)
            precomputed[ev.id] = cache
        return _blit_progressive_bitmap(ink_rgba, cache, progress, seed)  # type: ignore[arg-type]

    return None


def render_frames(
    image_path: str | Path,
    script: AnnotationScript,
    analysis: Optional[ImageAnalysisResult] = None,
    debug: bool = False,
    assets_dir: str | Path = "assets",
    frame_progress_cb: Optional[object] = None,
) -> Iterator[np.ndarray]:
    """Yield 30fps RGB24 frames with persistent baked highlights/ink and animated active strokes."""
    pil_bg = Image.open(image_path).convert("RGB")
    if pil_bg.size != (script.video_width, script.video_height):
        pil_bg = pil_bg.resize((script.video_width, script.video_height), Image.Resampling.LANCZOS)

    bg_rgb = np.array(pil_bg, dtype=np.uint8)
    h, w = bg_rgb.shape[:2]
    fps = script.fps
    total_frames = max(1, int(math.ceil(script.audio_duration * fps)))

    # Persistent layers for completed events (saves re-drawing finished annotations every frame)
    committed_highlight = np.full((h, w, 3), 255, dtype=np.uint8)
    committed_ink = np.zeros((h, w, 4), dtype=np.uint8)
    committed_ids: set[str] = set()
    precomputed: dict[str, object] = {}

    bg_float = bg_rgb.astype(np.float32) / 255.0
    cached_idle_frame: Optional[np.ndarray] = None

    for f_idx in range(total_frames):
        t = f_idx / float(fps)
        if callable(frame_progress_cb) and (f_idx % max(1, fps * 2) == 0 or f_idx == total_frames - 1):
            frame_progress_cb(f_idx + 1, total_frames)

        # 1. Bake any newly completed events into persistent layers
        newly_committed = False
        for ev in script.events:
            if ev.id not in committed_ids and t >= ev.t_end:
                _render_single_event(ev, 1.0, committed_highlight, committed_ink, precomputed, assets_dir)
                committed_ids.add(ev.id)
                newly_committed = True
        if newly_committed:
            cached_idle_frame = None

        # 2. Start frame layers from committed state (only copy if there are active events)
        active_events = [ev for ev in script.events if ev.id not in committed_ids and ev.t_start <= t < ev.t_end]

        if not active_events and not debug:
            if cached_idle_frame is None:
                hl_float = committed_highlight.astype(np.float32) / 255.0
                comp = bg_float * hl_float * 255.0
                ink_a = (committed_ink[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
                comp = committed_ink[:, :, :3].astype(np.float32) * ink_a + comp * (1.0 - ink_a)
                cached_idle_frame = np.clip(comp, 0, 255).astype(np.uint8)
            yield cached_idle_frame
            continue

        if active_events:
            frame_hl = committed_highlight.copy()
            frame_ink = committed_ink.copy()
        else:
            frame_hl = committed_highlight
            frame_ink = committed_ink

        tips: list[tuple[tuple[float, float], tuple[int, int, int], bool, float]] = []
        for ev in active_events:
            prog = (t - ev.t_start) / max(1e-5, (ev.t_end - ev.t_start))
            tip = _render_single_event(ev, prog, frame_hl, frame_ink, precomputed, assets_dir)
            if tip is not None:
                tips.append((tip, resolve_color(ev.color), ev.type == "highlight", prog))

        # 3. Composite: multiply highlights onto background, then alpha-over pen ink
        hl_float = frame_hl.astype(np.float32) / 255.0
        comp = bg_float * hl_float * 255.0

        ink_a = (frame_ink[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
        comp = frame_ink[:, :, :3].astype(np.float32) * ink_a + comp * (1.0 - ink_a)
        frame_rgb = np.clip(comp, 0, 255).astype(np.uint8)

        # 4. Draw visible stylus / marker nib on top of active stroke
        for tip_xy, col, is_hl, prog in tips:
            _draw_pen_cursor(frame_rgb, tip_xy, col, is_hl, prog)

        # 5. Optional debug overlay
        if debug and analysis is not None:
            _draw_debug_overlay(frame_rgb, analysis, script, t)

        yield frame_rgb


def render_single_frame_at(
    image_path: str | Path,
    script: AnnotationScript,
    t: float,
    analysis: Optional[ImageAnalysisResult] = None,
    debug: bool = False,
    assets_dir: str | Path = "assets",
) -> np.ndarray:
    """Render one frame at timestamp `t` seconds (used for inspection & tests)."""
    pil_bg = Image.open(image_path).convert("RGB")
    if pil_bg.size != (script.video_width, script.video_height):
        pil_bg = pil_bg.resize((script.video_width, script.video_height), Image.Resampling.LANCZOS)

    bg_rgb = np.array(pil_bg, dtype=np.uint8)
    h, w = bg_rgb.shape[:2]
    frame_hl = np.full((h, w, 3), 255, dtype=np.uint8)
    frame_ink = np.zeros((h, w, 4), dtype=np.uint8)
    precomputed: dict[str, object] = {}

    tips: list[tuple[tuple[float, float], tuple[int, int, int], bool, float]] = []
    for ev in script.events:
        if t < ev.t_start:
            continue
        if t >= ev.t_end:
            _render_single_event(ev, 1.0, frame_hl, frame_ink, precomputed, assets_dir)
        else:
            prog = (t - ev.t_start) / max(1e-5, (ev.t_end - ev.t_start))
            tip = _render_single_event(ev, prog, frame_hl, frame_ink, precomputed, assets_dir)
            if tip is not None:
                tips.append((tip, resolve_color(ev.color), ev.type == "highlight", prog))

    comp = (bg_rgb.astype(np.float32) / 255.0) * (frame_hl.astype(np.float32) / 255.0) * 255.0
    ink_a = (frame_ink[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    comp = frame_ink[:, :, :3].astype(np.float32) * ink_a + comp * (1.0 - ink_a)
    frame_rgb = np.clip(comp, 0, 255).astype(np.uint8)

    for tip_xy, col, is_hl, prog in tips:
        _draw_pen_cursor(frame_rgb, tip_xy, col, is_hl, prog)

    if debug and analysis is not None:
        _draw_debug_overlay(frame_rgb, analysis, script, t)

    return frame_rgb
