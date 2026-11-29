"""Generate a synthetic PW-style physics question image and TTS narration audio."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def generate_physics_question_image(out_path: str | Path) -> Path:
    """Create a 1920x1080 clean slide with a printed physics problem and solution workspace."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    # Subtle PW-inspired top header bar
    draw.rectangle([0, 0, w, 86], fill=(24, 34, 58))
    header_font = _load_font(34, bold=True)
    tag_font = _load_font(24, bold=True)
    draw.text((64, 24), "PHYSICS  |  KINEMATICS — JEE / NEET PRACTICE", fill=(255, 255, 255), font=header_font)
    draw.rounded_rectangle([1620, 20, 1856, 66], radius=12, fill=(239, 68, 68))
    draw.text((1656, 29), "1D MOTION", fill=(255, 255, 255), font=tag_font)

    # Question card at the top, leaving a large clean white workspace below (y=360..1040)
    draw.rounded_rectangle([56, 114, 1864, 344], radius=18, fill=(255, 255, 255), outline=(210, 218, 230), width=3)
    q_label_font = _load_font(30, bold=True)
    q_font = _load_font(36, bold=False)

    draw.text((92, 136), "Q1.", fill=(37, 99, 235), font=q_label_font)
    line1 = "A car starts from rest and accelerates uniformly at 4 m/s^2 for 5 seconds."
    line2 = "Find the final velocity of the car and the total distance travelled in this time."
    draw.text((164, 134), line1, fill=(22, 28, 38), font=q_font)
    draw.text((164, 194), line2, fill=(22, 28, 38), font=q_font)

    # Subtle divider hint for "Solution:" on top-left of free area? No — keep workspace blank for free-space detector!
    # Just a tiny corner watermark so workspace stays huge and clean.
    note_font = _load_font(22, bold=False)
    draw.text((92, 284), "Assume straight-line motion along the positive x-axis.", fill=(100, 112, 130), font=note_font)

    img.save(out, format="PNG")
    return out


def generate_narration_audio(out_mp3_path: str | Path, ffmpeg_exe: str) -> Path:
    """Synthesize natural teacher narration using macOS `say` and convert to MP3."""
    out = Path(out_mp3_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    aiff_path = out.with_suffix(".aiff")

    narration = (
        "Let us read the problem carefully. "
        "A car starts from rest, so initial velocity u equals zero meters per second. "
        "It accelerates uniformly at 4 meters per second squared, for a time of 5 seconds. "
        "We need to find the final velocity v, and the total distance s. "
        "Step one: using the first equation of motion, v equals u plus a t. "
        "Substituting u equals zero, a equals 4, and t equals 5, we get v equals 20 meters per second. "
        "Step two: using the second equation of motion, s equals u t plus half a t squared. "
        "Since u is zero, s equals one half times 4 times 25, which gives 50 meters. "
        "So the final answer is 20 meters per second, and 50 meters."
    )

    say_bin = shutil.which("say")
    if say_bin:
        subprocess.run(
            [say_bin, "-v", "Samantha", "-r", "168", "-o", str(aiff_path), narration],
            check=True,
        )
        subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(aiff_path), "-c:a", "libmp3lame", "-b:a", "192k", str(out)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        aiff_path.unlink(missing_ok=True)
        return out

    raise RuntimeError("macOS 'say' binary not found to generate sample narration.")


if __name__ == "__main__":
    from stages.compose import find_ffmpeg_executable

    img_path = generate_physics_question_image("samples/physics_question.png")
    mp3_path = generate_narration_audio("samples/physics_narration.mp3", find_ffmpeg_executable())
    print(f"Generated sample image: {img_path}")
    print(f"Generated sample audio: {mp3_path}")
