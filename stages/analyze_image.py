"""Stage 2: Image analysis — OCR bounding boxes, free-space rectangles, optional Gemini Vision."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from stages.schemas import BBox, FreeRegion, ImageAnalysisResult, OCRBox

_EASYOCR_READER = None


def _get_easyocr_reader(languages: tuple[str, ...] = ("en",), cache_dir: str | Path = ".cache"):
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        ocr_dir = Path(cache_dir) / "easyocr"
        user_net_dir = ocr_dir / "user_network"
        ocr_dir.mkdir(parents=True, exist_ok=True)
        user_net_dir.mkdir(parents=True, exist_ok=True)
        _EASYOCR_READER = easyocr.Reader(
            list(languages),
            gpu=False,
            verbose=False,
            model_storage_directory=str(ocr_dir),
            user_network_directory=str(user_net_dir),
        )
    return _EASYOCR_READER


def _split_wide_box_by_ink(
    gray: np.ndarray,
    bg_is_light: bool,
    bbox: BBox,
    text: str,
    confidence: float,
) -> list[tuple[str, BBox, float]]:
    """Split multi-word OCR boxes into word-level boxes using vertical whitespace gaps."""
    tokens = text.split()
    if len(tokens) <= 1 or bbox.width < 40:
        return [(text, bbox, confidence)]

    crop = gray[bbox.y1 : bbox.y2, bbox.x1 : bbox.x2]
    if crop.size == 0:
        return [(text, bbox, confidence)]

    if bg_is_light:
        ink = (crop < np.percentile(crop, 75) - 18).astype(np.uint8)
    else:
        ink = (crop > np.percentile(crop, 25) + 18).astype(np.uint8)

    col_sum = ink.sum(axis=0)
    is_space = col_sum == 0

    # Find contiguous whitespace runs inside the crop
    gaps: list[tuple[int, int]] = []
    in_gap = False
    gap_start = 0
    for x, empty in enumerate(is_space):
        if empty and not in_gap:
            in_gap = True
            gap_start = x
        elif not empty and in_gap:
            in_gap = False
            if gap_start > 2 and (x - gap_start) >= 3:
                gaps.append((gap_start, x))

    # Pick the (len(tokens) - 1) widest gaps if we have enough candidate gaps
    if len(gaps) >= len(tokens) - 1:
        # Rank gaps by width, keep the widest (N-1), then sort left-to-right
        top_gaps = sorted(gaps, key=lambda g: g[1] - g[0], reverse=True)[: len(tokens) - 1]
        top_gaps.sort(key=lambda g: g[0])
        boundaries = [0] + [(g[0] + g[1]) // 2 for g in top_gaps] + [bbox.width]
    else:
        # Proportional character-length split fallback (still accurate for monospace/clean fonts)
        total_chars = sum(max(len(t), 1) for t in tokens) + (len(tokens) - 1)
        boundaries = [0]
        cursor = 0
        for idx, tok in enumerate(tokens[:-1]):
            cursor += max(len(tok), 1) + 0.5
            x_split = int(round((cursor / total_chars) * bbox.width))
            x_split = max(boundaries[-1] + 4, min(x_split, bbox.width - 4))
            boundaries.append(x_split)
            cursor += 0.5
        boundaries.append(bbox.width)

    out: list[tuple[str, BBox, float]] = []
    for idx, tok in enumerate(tokens):
        sx1 = bbox.x1 + boundaries[idx]
        sx2 = bbox.x1 + boundaries[idx + 1]
        # Trim leading/trailing empty space if within crop
        if sx2 - sx1 >= 4:
            sub_col = col_sum[boundaries[idx] : boundaries[idx + 1]]
            nz = np.flatnonzero(sub_col > 0)
            if nz.size > 0:
                tx1 = sx1 + int(nz[0])
                tx2 = sx1 + int(nz[-1]) + 1
                if tx2 > tx1 + 2:
                    sx1, sx2 = max(bbox.x1, tx1 - 2), min(bbox.x2, tx2 + 2)
        if sx2 > sx1 + 2:
            out.append((tok, BBox(x1=sx1, y1=bbox.y1, x2=sx2, y2=bbox.y2), confidence))
    return out if out else [(text, bbox, confidence)]


def _run_easyocr(
    img_rgb: np.ndarray,
    gray: np.ndarray,
    bg_is_light: bool,
    cache_dir: str | Path = ".cache",
) -> list[OCRBox]:
    reader = _get_easyocr_reader(("en",), cache_dir=cache_dir)
    h, w = img_rgb.shape[:2]
    results = reader.readtext(
        img_rgb,
        detail=1,
        paragraph=False,
        width_ths=0.25,
        text_threshold=0.5,
    )

    raw_items: list[tuple[str, BBox, float]] = []
    for poly, text, conf in results:
        clean = str(text).strip()
        if not clean:
            continue
        xs = [int(round(p[0])) for p in poly]
        ys = [int(round(p[1])) for p in poly]
        x1 = max(0, min(xs))
        y1 = max(0, min(ys))
        x2 = min(w, max(xs))
        y2 = min(h, max(ys))
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            continue
        box = BBox(x1=x1, y1=y1, x2=x2, y2=y2)
        raw_items.extend(
            _split_wide_box_by_ink(gray, bg_is_light, box, clean, float(conf))
        )

    # Sort reading order: top-to-bottom (row bucketed), left-to-right
    # Filter out faint watermark hallucinations (e.g. light-gray slide logos misread as letters)
    filtered: list[tuple[str, BBox, float]] = []
    for txt, box, conf in raw_items:
        crop = gray[box.y1 : box.y2, box.x1 : box.x2]
        if crop.size == 0:
            continue
        if bg_is_light:
            contrast = float(np.median(gray)) - float(np.percentile(crop, 5))
        else:
            contrast = float(np.percentile(crop, 95)) - float(np.median(gray))
        if contrast < 55.0:
            continue
        filtered.append((txt, box, conf))

    filtered.sort(key=lambda item: (item[1].y1 // 24, item[1].x1))
    return [
        OCRBox(
            id=idx,
            text=txt,
            bbox=box,
            confidence=round(min(max(conf, 0.0), 1.0), 3),
            source="easyocr",
        )
        for idx, (txt, box, conf) in enumerate(filtered)
    ]


def _run_tesseract(img_rgb: np.ndarray) -> list[OCRBox]:
    import pytesseract

    h, w = img_rgb.shape[:2]
    data = pytesseract.image_to_data(img_rgb, output_type=pytesseract.Output.DICT)
    boxes: list[OCRBox] = []
    n = len(data["text"])
    for i in range(n):
        txt = str(data["text"][i]).strip()
        if not txt:
            continue
        conf_raw = float(data["conf"][i])
        if conf_raw < 10:
            continue
        x = max(0, int(data["left"][i]))
        y = max(0, int(data["top"][i]))
        bw = int(data["width"][i])
        bh = int(data["height"][i])
        x2 = min(w, x + bw)
        y2 = min(h, y + bh)
        if x2 <= x + 2 or y2 <= y + 2:
            continue
        boxes.append(
            OCRBox(
                id=len(boxes),
                text=txt,
                bbox=BBox(x1=x, y1=y, x2=x2, y2=y2),
                confidence=round(min(max(conf_raw / 100.0, 0.0), 1.0), 3),
                source="tesseract",
            )
        )
    return boxes


class _VisionBox(BaseModel):
    text: str
    ymin: int = Field(description="Normalized 0..1000 top coordinate")
    xmin: int = Field(description="Normalized 0..1000 left coordinate")
    ymax: int = Field(description="Normalized 0..1000 bottom coordinate")
    xmax: int = Field(description="Normalized 0..1000 right coordinate")


class _VisionDetectionResult(BaseModel):
    elements: list[_VisionBox] = Field(default_factory=list)


def _detect_with_gemini_vision(
    image_path: Path,
    width: int,
    height: int,
    existing_boxes: list[OCRBox],
    gray: Optional[np.ndarray] = None,
    bg_is_light: bool = True,
) -> list[OCRBox]:
    """Optional Gemini Vision pass to catch diagrams/equations OCR missed (normalized 0..1000)."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return []

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=12000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        pil_img = Image.open(image_path).convert("RGB")
        prompt = (
            "Analyze this educational slide image. "
            "Detect ONLY non-text diagrams, geometric figures, graphs, or complex mathematical equations "
            "that standard text OCR might miss. Do NOT return plain sentences or MCQ options. "
            "Return bounding boxes in standard normalized 0..1000 coordinates [ymin, xmin, ymax, xmax] "
            "and a short descriptive label."
        )

        response = None
        for model_name in ("gemini-3.1-flash-lite", "gemini-3.6-flash"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt, pil_img],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=_VisionDetectionResult,
                        temperature=0.1,
                    ),
                )
                break
            except Exception as exc:
                print(f"[analyze_image] Gemini Vision ({model_name}) failed: {exc}")
                response = None
        if response is None:
            return []

        parsed = _VisionDetectionResult.model_validate_json(response.text)
        extra: list[OCRBox] = []
        next_id = len(existing_boxes)
        bg_med = float(np.median(gray)) if gray is not None else 255.0
        existing_tokens = {re.sub(r"[^a-z0-9]", "", b.text.lower()) for b in existing_boxes}

        for el in parsed.elements:
            x1 = max(0, min(int(round(el.xmin * width / 1000.0)), width - 2))
            y1 = max(0, min(int(round(el.ymin * height / 1000.0)), height - 2))
            x2 = max(x1 + 4, min(int(round(el.xmax * width / 1000.0)), width))
            y2 = max(y1 + 4, min(int(round(el.ymax * height / 1000.0)), height))
            cand = BBox(x1=x1, y1=y1, x2=x2, y2=y2)

            if gray is not None:
                crop = gray[cand.y1 : cand.y2, cand.x1 : cand.x2]
                if crop.size == 0:
                    continue
                diff = (bg_med - crop.astype(np.float32)) if bg_is_light else (crop.astype(np.float32) - bg_med)
                if float(np.mean(diff > 55.0)) < 0.015:
                    continue

            lbl_tokens = [re.sub(r"[^a-z0-9]", "", tok.lower()) for tok in el.text.split()]
            lbl_tokens = [t for t in lbl_tokens if t]
            if lbl_tokens and all(t in existing_tokens for t in lbl_tokens):
                continue

            duplicate = False
            for ex in existing_boxes:
                ix1 = max(ex.bbox.x1, cand.x1)
                iy1 = max(ex.bbox.y1, cand.y1)
                ix2 = min(ex.bbox.x2, cand.x2)
                iy2 = min(ex.bbox.y2, cand.y2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    if inter / max(min(ex.bbox.area, cand.area), 1) > 0.55:
                        duplicate = True
                        break
            if not duplicate and el.text.strip():
                extra.append(
                    OCRBox(
                        id=next_id,
                        text=el.text.strip(),
                        bbox=cand,
                        confidence=0.9,
                        source="gemini_vision",
                    )
                )
                next_id += 1
        return extra
    except Exception:
        return []


def _largest_empty_rectangle(free_grid: np.ndarray) -> Optional[tuple[int, int, int, int, int]]:
    """Find largest all-True rectangle (r1, c1, r2, c2, area) in a 2D boolean grid."""
    rows, cols = free_grid.shape
    heights = np.zeros(cols, dtype=np.int32)
    best_area = 0
    best_rect: Optional[tuple[int, int, int, int, int]] = None

    for r in range(rows):
        row_vals = free_grid[r]
        heights = np.where(row_vals, heights + 1, 0)

        stack: list[tuple[int, int]] = []  # (start_col, height)
        for c in range(cols + 1):
            cur_h = int(heights[c]) if c < cols else 0
            start_c = c
            while stack and stack[-1][1] > cur_h:
                prev_c, prev_h = stack.pop()
                width = c - prev_c
                area = width * prev_h
                if area > best_area:
                    best_area = area
                    best_rect = (r - prev_h + 1, prev_c, r + 1, c, area)
                start_c = prev_c
            if not stack or stack[-1][1] < cur_h:
                stack.append((start_c, cur_h))

    return best_rect


def find_free_regions(
    img_rgb: np.ndarray,
    ocr_boxes: list[OCRBox],
    max_regions: int = 6,
    min_width: int = 240,
    min_height: int = 90,
    margin: int = 36,
) -> list[FreeRegion]:
    """Threshold image, mask OCR/foreground content, and extract ranked empty rectangles."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Background intensity estimated from modal/median intensity; threshold at 52 so faint
    # slide watermarks (e.g. light-gray PW logo) remain writable while ink & borders block.
    bg_val = float(np.median(gray))
    diff = np.abs(gray.astype(np.float32) - bg_val)
    _, thresh = cv2.threshold(diff.astype(np.uint8), 52, 255, cv2.THRESH_BINARY)

    # Also mark all OCR bounding boxes (plus safety padding) as occupied
    for box in ocr_boxes:
        pad = 16
        x1 = max(0, box.bbox.x1 - pad)
        y1 = max(0, box.bbox.y1 - pad)
        x2 = min(w, box.bbox.x2 + pad)
        y2 = min(h, box.bbox.y2 + pad)
        thresh[y1:y2, x1:x2] = 255

    # Dilate occupied ink/cards so annotations keep breathing room
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (35, 35))
    occupied = cv2.dilate(thresh, kernel, iterations=1) > 0

    # Enforce outer page margins
    m_x = min(margin, w // 10)
    m_y = min(margin, h // 10)
    occupied[:m_y, :] = True
    occupied[h - m_y :, :] = True
    occupied[:, :m_x] = True
    occupied[:, w - m_x :] = True

    # Downsample to grid for fast exact maximal rectangle extraction
    cell = max(8, min(16, min(w, h) // 60))
    gh = h // cell
    gw = w // cell
    trimmed = occupied[: gh * cell, : gw * cell]
    cell_occ = trimmed.reshape(gh, cell, gw, cell).any(axis=(1, 3))
    free_grid = ~cell_occ

    raw_rects: list[BBox] = []
    work_grid = free_grid.copy()
    gap_cells = max(1, 20 // cell)

    for _ in range(max_regions * 2):
        res = _largest_empty_rectangle(work_grid)
        if res is None:
            break
        r1, c1, r2, c2, _ = res
        x1, y1 = c1 * cell, r1 * cell
        x2, y2 = min(w, c2 * cell), min(h, r2 * cell)
        bw, bh = x2 - x1, y2 - y1
        if bw < min_width or bh < min_height:
            # Mask this tiny pocket and continue in case another exists
            work_grid[r1:r2, c1:c2] = False
            continue

        raw_rects.append(BBox(x1=x1, y1=y1, x2=x2, y2=y2))
        mr1 = max(0, r1 - gap_cells)
        mr2 = min(gh, r2 + gap_cells)
        mc1 = max(0, c1 - gap_cells)
        mc2 = min(gw, c2 + gap_cells)
        work_grid[mr1:mr2, mc1:mc2] = False
        if len(raw_rects) >= max_regions:
            break

    # Rank largest usable regions first so the main solution workspace is always R0
    raw_rects.sort(key=lambda b: (-b.area, b.y1, b.x1))
    top_rects = raw_rects[:max_regions]

    return [
        FreeRegion(
            id=f"R{idx}",
            bbox=rect,
            area=rect.area,
            rank=idx + 1,
        )
        for idx, rect in enumerate(top_rects)
    ]


def analyze_image(
    image_path: str | Path,
    use_vision: bool = True,
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
) -> ImageAnalysisResult:
    """Run OCR + free-space detection (+ optional Gemini Vision) on the background image."""
    img_file = Path(image_path)
    if not img_file.exists():
        raise FileNotFoundError(f"Image file not found: {img_file}")

    import hashlib

    h_bytes = hashlib.sha256(img_file.read_bytes()).hexdigest()[:16]
    vision_tag = "vis" if (use_vision and os.environ.get("GEMINI_API_KEY", "").strip()) else "novis"
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"image_analysis_{h_bytes}_{vision_tag}_v3.json"

    if use_cache and cache_path.exists():
        return ImageAnalysisResult.model_validate_json(cache_path.read_text(encoding="utf-8"))

    pil_img = Image.open(img_file).convert("RGB")
    img_rgb = np.array(pil_img)
    height, width = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    bg_is_light = float(np.median(gray)) >= 128.0

    ocr_boxes: list[OCRBox] = []
    try:
        ocr_boxes = _run_easyocr(img_rgb, gray, bg_is_light, cache_dir=cache_dir)
    except Exception as exc:
        print(f"[analyze_image] EasyOCR failed ({exc}); falling back to Tesseract...")
        ocr_boxes = []

    if not ocr_boxes:
        try:
            ocr_boxes = _run_tesseract(img_rgb)
        except Exception as exc:
            print(f"[analyze_image] Tesseract fallback unavailable ({exc}).")
            ocr_boxes = []

    if use_vision:
        extra_boxes = _detect_with_gemini_vision(img_file, width, height, ocr_boxes, gray=gray, bg_is_light=bg_is_light)
        ocr_boxes.extend(extra_boxes)

    free_regions = find_free_regions(img_rgb, ocr_boxes)
    result = ImageAnalysisResult(
        width=width,
        height=height,
        ocr_boxes=ocr_boxes,
        free_regions=free_regions,
    )
    try:
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except OSError:
        pass
    return result
