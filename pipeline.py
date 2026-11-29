"""End-to-end Automated Annotation System pipeline & CLI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

from stages.analyze_image import analyze_image
from stages.compose import compose_video, get_media_duration
from stages.planner import plan_annotations, plan_fallback
from stages.renderer import render_frames
from stages.schemas import AnnotationScript, ImageAnalysisResult, TranscriptResult
from stages.transcribe import transcribe_audio

ProgressCallback = Callable[[str, float], None]


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


_load_dotenv()


def _ensure_even_image(image_path: Path, cache_dir: Path) -> Path:
    """Ensure image dimensions are even for H.264 yuv420p encoding."""
    with Image.open(image_path) as im:
        w, h = im.size
        if w % 2 == 0 and h % 2 == 0:
            return image_path
        nw = w - (w % 2)
        nh = h - (h % 2)
        cache_dir.mkdir(parents=True, exist_ok=True)
        even_path = cache_dir / f"{image_path.stem}_even.png"
        im.convert("RGB").crop((0, 0, nw, nh)).save(even_path, format="PNG")
        return even_path


def run_pipeline(
    image_path: str | Path,
    audio_path: str | Path,
    out_path: str | Path,
    fps: int = 30,
    whisper_model: str = "base",
    debug: bool = False,
    use_cache: bool = True,
    use_vision: bool = True,
    force_fallback: bool = False,
    cache_dir: str | Path = ".cache",
    assets_dir: str | Path = "assets",
    script_out: Optional[str | Path] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, object]:
    """Run all 5 stages and return paths + structured artifacts."""
    def _notify(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(msg, frac)

    cache_root = Path(cache_dir)
    img_file = _ensure_even_image(Path(image_path), cache_root)
    aud_file = Path(audio_path)
    out_file = Path(out_path)

    _notify("Stage 1/5: Transcribing audio with word timestamps...", 0.10)
    transcript: TranscriptResult = transcribe_audio(
        aud_file,
        model_size=whisper_model,
        cache_dir=cache_root,
        use_cache=use_cache,
    )

    _notify("Stage 2/5: Analyzing image (OCR + free-space detection)...", 0.30)
    analysis: ImageAnalysisResult = analyze_image(
        img_file,
        use_vision=use_vision and not force_fallback,
        cache_dir=cache_root,
        use_cache=use_cache,
    )

    _notify("Stage 3/5: Planning synchronized annotations...", 0.50)
    if force_fallback:
        script: AnnotationScript = plan_fallback(transcript, analysis, fps=fps)
    else:
        script = plan_annotations(
            transcript,
            analysis,
            fps=fps,
            status_cb=lambda msg: _notify(msg, 0.56),
        )

    if script_out is not None:
        s_path = Path(script_out)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(script.model_dump_json(indent=2), encoding="utf-8")

    _notify("Stage 4/5: Rendering natural strokes & handwriting frames...", 0.68)
    frames = render_frames(
        img_file,
        script,
        analysis=analysis,
        debug=debug,
        assets_dir=assets_dir,
        frame_progress_cb=lambda done, tot: _notify(
            f"Stage 4/5: Rendering & encoding video ({done}/{tot} frames)...",
            0.68 + 0.27 * (done / max(1, tot)),
        ),
    )

    _notify("Stage 4-5/5: Streaming frames to FFmpeg (H.264 + AAC)...", 0.68)
    compose_video(
        frames=frames,
        audio_path=aud_file,
        out_path=out_file,
        width=script.video_width,
        height=script.video_height,
        fps=script.fps,
        duration=transcript.duration,
    )

    out_duration = get_media_duration(out_file)
    _notify("Done!", 1.0)

    return {
        "out_path": str(out_file),
        "audio_duration": transcript.duration,
        "video_duration": round(out_duration, 3),
        "planner_mode": script.planner_mode,
        "event_count": len(script.events),
        "ocr_count": len(analysis.ocr_boxes),
        "free_region_count": len(analysis.free_regions),
        "transcript": transcript,
        "analysis": analysis,
        "script": script,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated Annotation System (PW-style video generator)")
    parser.add_argument("--image", required=True, help="Path to static question background image")
    parser.add_argument("--audio", required=True, help="Path to teacher narration audio")
    parser.add_argument("--out", required=True, help="Output MP4 path")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate (default: 30)")
    parser.add_argument("--whisper-model", default="base", help="faster-whisper model size (tiny/base/small)")
    parser.add_argument("--debug", action="store_true", help="Overlay OCR boxes, free regions, and event timeline")
    parser.add_argument("--no-cache", action="store_true", help="Bypass transcript and image analysis JSON caches")
    parser.add_argument("--no-vision", action="store_true", help="Disable Gemini Vision supplement even if key is set")
    parser.add_argument("--fallback-only", action="store_true", help="Force rule-based fallback planner")
    parser.add_argument("--script-out", default=None, help="Optional path to save validated annotation script JSON")
    args = parser.parse_args()

    def _cli_log(msg: str, frac: float) -> None:
        print(f"[{int(frac * 100):3d}%] {msg}")

    summary = run_pipeline(
        image_path=args.image,
        audio_path=args.audio,
        out_path=args.out,
        fps=args.fps,
        whisper_model=args.whisper_model,
        debug=args.debug,
        use_cache=not args.no_cache,
        use_vision=not args.no_vision,
        force_fallback=args.fallback_only,
        script_out=args.script_out,
        progress_cb=_cli_log,
    )
    print(
        json.dumps(
            {
                "out_path": summary["out_path"],
                "planner_mode": summary["planner_mode"],
                "audio_duration": summary["audio_duration"],
                "video_duration": summary["video_duration"],
                "event_count": summary["event_count"],
                "ocr_count": summary["ocr_count"],
                "free_region_count": summary["free_region_count"],
                "gemini_key_present": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
